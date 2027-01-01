import argparse
import hashlib
import io
import json
import pathlib
import sys
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from eb_lane import CLIP, JD_GAIA, ephem_table, prep
from injection import inject_box, load_control

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

HOME = pathlib.Path.home() / "r1-gaia-data"
DATA = HOME / "dasch"
EPOCH = HOME / "gaia_dr4" / "epoch_phot" / "epoch_priority_2026-12-07_b5"
ERAS = (("A", -np.inf, 1925.0), ("B", 1925.0, 1953.0), ("C", 1968.0, np.inf))
HALF_W, STEP, FLOOR = 3.0, 0.025, 0.05
Z_PLATE, Z_GAIA, MIN_PLATE, MIN_GAIA, MIN_OUT = 5.0, 3.0, 8, 3, 20
N_BOOT = 200
SHAPE = "gauss"


def set_shape(shape):
    global SHAPE
    SHAPE = shape


def window(dur, gap):
    return min(HALF_W * dur, (gap if np.isfinite(gap) else 0.5) / 2)


def shifts(dur, half):
    n = max(int(np.floor(half / (STEP * dur) + 1e-9)), 4)
    return np.arange(-n, n + 1) * STEP * dur


def z_grid(x, vals, kind, dur, half, W):
    S = shifts(dur, half)
    y = x[None, :] - S[:, None]
    M = (np.abs(y - np.rint(y)) < dur / 2).astype(float)
    n = M @ W
    N = W.sum(0)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "b":
            k = M @ (W * vals[:, None])
            F = (W * vals[:, None]).sum(0)[None, :]
            p0 = (F - k + 1) / (N - n + 2)
            if SHAPE == "gauss":
                d = y - np.rint(y)
                G = np.exp(-0.5 * (d / (dur / 4)) ** 2) * M
                gw = G @ W
                neff = gw ** 2 / ((G ** 2) @ W)
                z = ((G @ (W * vals[:, None])) / gw - p0) / np.sqrt(p0 * (1 - p0) / neff)
            else:
                z = (k - n * p0) / np.sqrt(n * p0 * (1 - p0))
        else:
            sm = 1.4826 * np.median(np.abs(vals - np.median(vals)))
            Si = M @ (W * vals[:, None])
            St = (W * vals[:, None]).sum(0)[None, :]
            if SHAPE == "gauss":
                d = y - np.rint(y)
                G = np.exp(-0.5 * (d / (dur / 4)) ** 2) * M
                gw = G @ W
                neff = gw ** 2 / ((G ** 2) @ W)
                z = ((G @ (W * vals[:, None])) / gw - (St - Si) / (N - n)) / (sm * np.sqrt(1 / neff + 1 / (N - n)))
            else:
                z = (Si / n - (St - Si) / (N - n)) / (sm * np.sqrt(1 / n + 1 / (N - n)))
    return S, z, n, N


def era_shift(x, vals, kind, dur, half, min_in, z_min, rng):
    out = {"s": np.nan, "s_err": np.nan, "z": np.nan, "n_in": 0, "n_rows": len(x), "edge": False}
    if len(x) < min_in + MIN_OUT:
        return out
    S, z, n, N = z_grid(x, vals, kind, dur, half, np.ones((len(x), 1)))
    z = np.where((n >= min_in) & (N - n >= MIN_OUT), z, -np.inf)[:, 0]
    i = int(np.argmax(z))
    out.update(z=float(z[i]), n_in=int(n[i, 0]))
    if not np.isfinite(z[i]) or z[i] < z_min:
        return out
    tie = z >= z[i] - 1e-9
    out["edge"] = bool(tie[0] or tie[-1])
    if out["edge"]:
        return out
    near = z >= np.sqrt(max(z[i] ** 2 - 1.0, 0.0))
    lo, hi = i, i
    while lo > 0 and near[lo - 1]:
        lo -= 1
    while hi < len(S) - 1 and near[hi + 1]:
        hi += 1
    _, zb, nb, Nb = z_grid(x, vals, kind, dur, half, rng.poisson(1.0, (len(x), N_BOOT)).astype(float))
    zb = np.where((nb >= min_in) & (Nb - nb >= MIN_OUT), zb, -np.inf)
    ok = np.isfinite(zb).any(0)
    zb = zb[:, ok]
    tb = zb >= zb.max(0)[None, :] - 1e-9
    best = (S[:, None] * tb).sum(0) / tb.sum(0)
    if ok.sum() < 20:
        return out
    err = max(1.4826 * np.median(np.abs(best - np.median(best))), (S[hi] - S[lo]) / 2, FLOOR * dur)
    out.update(s=float(S[tie].mean()), s_err=float(err))
    return out


def plate_eras(p, T0, P, phi_e, dur, half, kind, rng):
    t, cov, faint, det, r, _ = p
    yr = 2010.0 + t / 365.25
    x = (t - T0) / P - phi_e
    rows = []
    for lab, a, b in ERAS:
        e = (yr >= a) & (yr < b)
        m = e & (cov if kind == "b" else det)
        vals = faint[m].astype(float) if kind == "b" else r[m]
        rec = era_shift(x[m], vals, kind, dur, half, MIN_PLATE, Z_PLATE, rng)
        rows.append({"era": lab, "E": float(np.mean(x[m])) if m.any() else np.nan,
                     "year": float(np.mean(yr[m])) if m.any() else np.nan, **rec})
    return rows


def gaia_era(g, T0, P, phi_e, dur, half, rng):
    if g is None or len(g) == 0:
        return {"era": "G", "E": np.nan, "year": np.nan, "s": np.nan, "s_err": np.nan, "z": np.nan, "n_in": 0,
                "n_rows": 0, "edge": False}
    t, m = g.g_obs_time.values, g.g_mag.values
    x = (t - T0) / P - phi_e
    rec = era_shift(x, np.clip(m - np.median(m), *CLIP), "m", dur, half, MIN_GAIA, Z_GAIA, rng)
    return {"era": "G", "E": float(np.mean(x)), "year": float(2010.0 + np.mean(t) / 365.25), **rec}


def curvature(e, P):
    E = np.array([r["E"] for r in e]) / 1000.0
    w = 1.0 / np.array([r["s_err"] for r in e])
    A = np.vander(E, 3) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, np.array([r["s"] for r in e]) * w, rcond=None)
    return coef[0] * P / 1e6


def fit(eras, P):
    e = [r for r in eras if np.isfinite(r["s"]) and np.isfinite(r["s_err"])]
    n_plate = sum(r["era"] != "G" for r in e)
    out = {"n_eras": len(e), "n_plate_eras": n_plate, "eras_used": "".join(r["era"] for r in e)}
    if len(e) < 3 or n_plate < 2:
        return {**out, "chi2_lin": np.nan, "chi2_quad": np.nan, "dchi2": np.nan, "c": np.nan, "c_err": np.nan,
                "pdot": np.nan, "slope_cyc": np.nan, "robust": False}
    c_all = curvature(e, P)
    drops = [curvature([r for r in e if r is not q], P) for q in e if q["era"] != "G"]
    out["robust"] = bool(len(e) >= 4 and all(np.sign(d) == np.sign(c_all) for d in drops))
    E = np.array([r["E"] for r in e]) / 1000.0
    y = np.array([r["s"] for r in e]) * P
    w = 1.0 / (np.array([r["s_err"] for r in e]) * P)
    res = {}
    for deg in (1, 2):
        A = np.vander(E, deg + 1) * w[:, None]
        coef, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        res[deg] = (float(((A @ coef - y * w) ** 2).sum()), coef, A)
    c, A = res[2][1][0], res[2][2]
    cov = np.linalg.pinv(A.T @ A)
    c_days = c / 1e6
    return {**out, "chi2_lin": res[1][0], "chi2_quad": res[2][0], "dchi2": res[1][0] - res[2][0], "c": c_days,
            "c_err": float(np.sqrt(cov[0, 0])) / 1e6, "pdot": 2 * c_days / P, "slope_cyc": float(res[1][1][0] / 1e3 / P)}


def gaia_index():
    idx = {}
    for z in sorted(EPOCH.glob("batch_*.zip")):
        for nm in zipfile.ZipFile(z).namelist():
            idx[int(nm.rsplit("_", 1)[1].removesuffix(".csv"))] = (z, nm)
    return idx


def load_gaia(idx, sid):
    if sid not in idx:
        return None
    z, nm = idx[sid]
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read(nm)), usecols=["g_obs_time", "g_mag"])
    return d[np.isfinite(d.g_obs_time) & np.isfinite(d.g_mag)]


def real_job(args):
    r, idx = args
    rng = np.random.default_rng(SEED + int(r["id"][5:]))
    c, ref = load_control(r["id"])
    p = prep(c, ref)
    half = window(r["dur"], r["gap"])
    eras = plate_eras(p, r["T0"], r["P"], r["phi_e"], r["dur"], half, r["kind"], rng)
    eras.append(gaia_era(load_gaia(idx, int(r["id"][5:])), r["T0"], r["P"], r["phi_e"], r["dur"], half, rng))
    for e in eras:
        e["id"] = r["id"]
    return eras


def inject_gauss(c, ph_w, depth, sig_w=0.25):
    c = c.copy()
    m = c.det.values
    newmag = c.mag.values + np.where(m, depth * np.exp(-0.5 * (ph_w / sig_w) ** 2), 0.0)
    gone = m & ~(newmag <= c.lim.values)
    c["mag"] = np.where(gone, np.nan, newmag)
    c["det"] = m & ~gone
    return c


def null_job(args):
    r, eph, g_errs, profile = args
    rng = np.random.default_rng(SEED + zlib.crc32(f"{r['id']}|{r['src']}|{r['depth']}|{profile}".encode()))
    c, ref = load_control(r["id"])
    T0, phi_e, dur, P0 = eph["T0"], eph["phi_e"], r["dur"], r["P0"]
    t = prep(c, ref)[0]
    fq = 1.0 / P0 + r["delta_true"] / (T0 - t.min())
    x = (c.jd.values - JD_GAIA - T0) * fq - phi_e
    if profile == "box":
        ci = inject_box(c, np.abs(x - np.rint(x)) < dur / 2, r["depth"])
    else:
        ci = inject_gauss(c, (x - np.rint(x)) / dur, r["depth"])
    p = prep(ci, ref)
    eras = plate_eras(p, T0, r["P"], phi_e, dur, window(dur, eph["gap"]), r["kind"], rng)
    ge = float(rng.choice(g_errs))
    eras.append({"era": "G", "E": 0.0, "year": 2010.0 + T0 / 365.25, "s": float(rng.normal(0.0, ge * dur)),
                 "s_err": ge * dur, "z": np.nan, "n_in": 0, "n_rows": 0, "edge": False})
    for e in eras:
        e.update(id=r["id"], src=r["src"], depth=r["depth"])
    return eras


def choose(df, tb, tm):
    pb = (df.z_b >= tb) & (df.ns_b >= 2)
    pm = (df.z_m >= tm) & (df.ns_m >= 2)
    use_m = pm & (~pb | (df.z_m / tm >= df.z_b / tb))
    return df.assign(kind=np.where(use_m, "m", "b"), P=np.where(use_m, df.P_m, df.P_b), passed=pb | pm)


def per_star(eras, keys):
    rows = []
    for k, g in eras.groupby(keys, sort=False):
        P = g.P.iloc[0]
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "P": P,
                     **fit(g.to_dict("records"), P)})
    return pd.DataFrame(rows)


def plot(st, er, rank, od, eph):
    r = st
    e = er[er.id == r.id]
    c, ref = load_control(r.id)
    t, cov, faint, det, res, _ = prep(c, ref)
    x = (t - r.T0) / r.P - r.phi_e
    ph = (x - np.rint(x)) / r.dur
    yr = 2010.0 + t / 365.25
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    ok = e[np.isfinite(e.s)]
    axs[0].errorbar(ok.year, ok.s * r.P, yerr=ok.s_err * r.P, fmt="o", color="k", ms=4)
    for _, q in ok.iterrows():
        axs[0].annotate(q.era, (q.year, q.s * r.P), fontsize=7, xytext=(4, 4), textcoords="offset points")
    axs[0].axhline(0, color="0.6", lw=0.6)
    axs[0].set_xlabel("year", fontsize=7)
    axs[0].set_ylabel("O - C (days)", fontsize=7)
    for (lab, a, b), col in zip(ERAS, ("C0", "C2", "C3")):
        m = (yr >= a) & (yr < b) & (np.abs(ph) < 4)
        axs[1].plot(ph[m & det], res[m & det], ".", ms=3, color=col, label=f"{lab} detections")
        axs[1].plot(ph[m & cov & ~det], np.full((m & cov & ~det).sum(), CLIP[1]), "v", ms=3, color=col, alpha=0.4)
    axs[1].axvspan(-0.5, 0.5, color="0.9")
    axs[1].invert_yaxis()
    axs[1].set_xlabel("phase from predicted eclipse (eclipse widths)", fontsize=7)
    axs[1].legend(fontsize=6)
    for ax in axs:
        ax.tick_params(labelsize=7)
    fig.suptitle(f"#{rank} {r.id}  P {r.P:.5f} d  eras {r.eras_used}  dchi2 {r.dchi2:.1f}  Pdot {r.pdot:.2e}  "
                 f"G {r.g_median:.2f}  depth {r.depth_gaia:.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(od / f"{rank:03d}_{r.id}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-null", type=int, default=400, help="recovered injections per depth")
    ap.add_argument("--n-plots", type=int, default=40)
    ap.add_argument("--shape", choices=["gauss", "box"], default="gauss", help="score m weighting (v3 used box)")
    a = ap.parse_args()
    global SHAPE
    SHAPE = a.shape
    od = DATA / "search" / f"ebtiming_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    rep = json.loads((DATA / "clean" / "ebinj_v1_2026-12-06" / "report.json").read_text())
    tb, tm = rep["either"]["thr_b"], rep["either"]["thr_m"]
    eph = ephem_table().set_index("id")
    sec = pd.read_parquet(HOME / "gaia_dr4" / "tier_a1_2026-12-02.parquet", columns=["SOURCE_ID", "derived_primary_ecl_phase",
                                                                              "derived_secondary_ecl_phase"])
    sep = (sec.derived_secondary_ecl_phase - sec.derived_primary_ecl_phase) % 1.0
    eph["gap"] = pd.Series(np.minimum(sep, 1 - sep).values, index="gdr4_" + sec.SOURCE_ID.astype(str)).reindex(eph.index)

    cand = choose(pd.read_csv(DATA / "search" / "eb_v1_2026-12-06" / "candidates.csv"), tb, tm)
    cand = cand[cand.passed].drop(columns=["T0", "phi_e", "dur", "P0"], errors="ignore").join(
        eph[["T0", "phi_e", "dur", "P0", "gap"]], on="id")
    idx = gaia_index()
    print(f"{len(cand)} EB passes; Gaia epoch photometry for {sum(int(i[5:]) in idx for i in cand.id)} of them",
          flush=True)
    od.mkdir(parents=True)
    with ProcessPoolExecutor(a.workers, initializer=set_shape, initargs=(a.shape,)) as ex:
        er = pd.DataFrame([e for rows in ex.map(real_job, [(r, idx) for r in cand.to_dict("records")], chunksize=4)
                           for e in rows])
    er = er.merge(cand[["id", "P", "kind", "dur"]], on="id")
    er.to_parquet(od / "eras.parquet", index=False)
    g = er[(er.era == "G") & np.isfinite(er.s)]
    g_errs = (g.s_err / g.dur).values
    print(f"Gaia era counts for {len(g)}; |s_G| / width median {np.median(np.abs(g.s / g.dur)):.2f}", flush=True)

    runs = pd.read_parquet(DATA / "clean" / "ebinj_v1_2026-12-06" / "runs.parquet")
    runs = choose(runs[runs.depth > 0], tb, tm)
    runs = runs[runs.passed & runs.src.isin(eph.index)]
    runs = pd.concat([d.sample(min(a.n_null, len(d)), random_state=SEED) for _, d in runs.groupby("depth")])
    jobs = [(r, eph.loc[r["src"], ["T0", "phi_e", "gap"]].to_dict(), g_errs, prof) for prof in ("box", "gauss")
            for r in runs.to_dict("records")]
    print(f"null: {len(jobs) // 2} recovered injections, each as a box and as a Gaussian eclipse", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=set_shape, initargs=(a.shape,)) as ex:
        ne = pd.DataFrame([{**e, "profile": j[3]} for j, rows in zip(jobs, ex.map(null_job, jobs, chunksize=4))
                           for e in rows])
    ne = ne.merge(runs[["id", "src", "depth", "P", "kind"]], on=["id", "src", "depth"])
    ne.to_parquet(od / "null_eras.parquet", index=False)

    st = per_star(er, ["id"]).merge(cand[["id", "kind", "score", "dur", "T0", "phi_e", "P0", "ra", "dec", "g_median",
                                         "depth_gaia", "model_type"]], on="id")
    nu = per_star(ne, ["profile", "id", "src", "depth"])
    nu.to_parquet(od / "null.parquet", index=False)
    thr_by = nu.groupby("profile").dchi2.quantile(0.99).to_dict()
    thr = float(max(thr_by.values()))
    st["pass"] = st.dchi2 >= thr
    st.to_parquet(od / "stars.parquet", index=False)
    out = st[st["pass"]].sort_values("dchi2", ascending=False).reset_index(drop=True)
    out.index += 1
    out.round(6).to_csv(od / "candidates.csv", index_label="rank")

    n_fit = int(st.dchi2.notna().sum())
    rep_out = {
        "n_passes": len(cand), "n_with_gaia_epoch": int((er.era == "G").groupby(er.id).first().count()),
        "era_counts": {k: int(v) for k, v in er[np.isfinite(er.s)].era.value_counts().items()},
        "gaia_anchor": {"n": len(g), "median_abs_s_widths": float(np.median(np.abs(g.s / g.dur))) if len(g) else None,
                        "share_within_half_width": float((np.abs(g.s / g.dur) < 0.5).mean()) if len(g) else None,
                        "median_err_widths": float(np.median(g_errs)) if len(g) else None},
        "null": {prof: {"n": len(d), "n_with_dchi2": int(d.dchi2.notna().sum()),
                        "thr_dchi2_far1pct": float(thr_by[prof]),
                        "dchi2_quantiles": d.dchi2.quantile([0.5, 0.9, 0.95, 0.99]).round(2).to_dict(),
                        "chi2_lin_over_dof_median": float((d.chi2_lin / (d.n_eras - 2)).median()),
                        "far_at_used_thr": float((d.dchi2 >= thr).sum() / max(d.dchi2.notna().sum(), 1)),
                        "far_robust_at_used_thr": float(((d.dchi2 >= thr) & d.robust).sum() / max(d.dchi2.notna().sum(), 1)),
                        "n_4plus_eras": int((d.n_eras >= 4).sum())}
                 for prof, d in nu.groupby("profile")},
        "thr_dchi2_used": thr,
        "real": {"n_with_dchi2": n_fit, "n_pass": int(st["pass"].sum()), "expected_false": 0.01 * n_fit,
                 "n_pass_robust": int((st["pass"] & st.robust).sum()), "n_4plus_eras": int((st.n_eras >= 4).sum()),
                 "dchi2_quantiles": st.dchi2.quantile([0.5, 0.9, 0.95, 0.99]).round(2).to_dict(),
                 "chi2_lin_over_dof_median": float((st.chi2_lin / (st.n_eras - 2)).median()),
                 "eras_used": st.eras_used.value_counts().to_dict()},
    }
    with open(od / "report.json", "w") as fh:
        json.dump(rep_out, fh, indent=1, default=float)
    print(json.dumps(rep_out, indent=1, default=float))
    show = ["id", "P", "eras_used", "robust", "dchi2", "pdot", "c", "c_err", "slope_cyc", "kind", "g_median", "depth_gaia"]
    print(out[show].head(40).to_string())
    dd = od / "diag"
    dd.mkdir()
    for rank, r in out.head(a.n_plots).iterrows():
        plot(r, er, rank, dd, eph)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
