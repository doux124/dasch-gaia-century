import argparse
import hashlib
import json
import pathlib
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from injection import inject_box, load_control
from single_event_v2 import COVER, FADE

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

HOME = pathlib.Path.home() / "r1-gaia-data"
DATA = HOME / "dasch"
JD_GAIA = 2455197.5
SPAN, MAX_TRIALS, MIN_IN = 0.5, 1500, 5
DEPTHS = (0.3, 0.5, 0.75, 1.0)
CLIP = (-1.0, 1.5)


def ephem_table():
    g = pd.read_parquet(HOME / "gaia_dr4" / "tier_a1_2026-12-02.parquet")
    g["id"] = "gdr4_" + g.SOURCE_ID.astype(str)
    g = g.rename(columns={"reference_time": "T0", "derived_primary_ecl_phase": "phi_e",
                          "derived_primary_ecl_duration": "dur", "derived_primary_ecl_depth": "depth_gaia"})
    g["P0"] = 1.0 / g.frequency
    return g[g.dur.notna() & (g.dur > 0) & g.phi_e.notna()]


def prep(c, ref):
    u = c[c.use.values]
    t = u.jd.values - JD_GAIA
    cov = u.lim.values >= ref + COVER
    faint = cov & ((~u.det.values) | (u.mag.values > ref + FADE))
    det = u.det.values.copy()
    r = np.clip(u.mag.values - ref, *CLIP)
    return t, cov, faint, det, r, u.series.astype(str).values


def grid(t, T0, P0, dur):
    D = T0 - t.min()
    step = dur / 4
    n = int(min(MAX_TRIALS, 2 * SPAN / step + 1))
    delta = np.linspace(-SPAN, SPAN, n)
    return delta, 1.0 / P0 + delta / D


def in_ecl(t, fq, T0, phi_e, dur):
    x = np.outer(fq, t - T0) - phi_e
    return np.abs(x - np.rint(x)) < dur / 2


def scan(t, cov, faint, det, r, ser, T0, P0, phi_e, dur):
    delta, fq = grid(t, T0, P0, dur)
    tc, fc = t[cov], faint[cov].astype(float)
    td, rd = t[det], r[det]
    Nc, Fc, Nd, Sd = len(tc), fc.sum(), len(td), rd.sum()
    s = 1.4826 * np.median(np.abs(rd - np.median(rd))) if Nd else np.nan
    zb = np.full(len(fq), -np.inf)
    zm = np.full(len(fq), -np.inf)
    off = np.full(len(fq), np.nan)
    nb = np.zeros(len(fq), int)
    nm = np.zeros(len(fq), int)
    for a in range(0, len(fq), 250):
        sl = slice(a, a + 250)
        if Nc:
            M = in_ecl(tc, fq[sl], T0, phi_e, dur)
            n = M.sum(1)
            k = M @ fc
            with np.errstate(divide="ignore", invalid="ignore"):
                p0 = (Fc - k + 1) / (Nc - n + 2)
                z = (k - n * p0) / np.sqrt(n * p0 * (1 - p0))
            z[(n < MIN_IN) | (Nc - n < 50)] = -np.inf
            zb[sl], nb[sl] = z, n
        if Nd and s > 0:
            M = in_ecl(td, fq[sl], T0, phi_e, dur)
            n = M.sum(1)
            si = M @ rd
            with np.errstate(divide="ignore", invalid="ignore"):
                o = si / n - (Sd - si) / (Nd - n)
                z = o / (s * np.sqrt(1 / n + 1 / (Nd - n)))
            z[(n < MIN_IN) | (Nd - n < 50)] = -np.inf
            zm[sl], nm[sl], off[sl] = z, n, o
    out = {"n_trials": len(fq)}
    for lab, z, nn in (("b", zb, nb), ("m", zm, nm)):
        i = int(np.argmax(z))
        out[f"z_{lab}"], out[f"delta_{lab}"], out[f"P_{lab}"], out[f"n_{lab}"] = float(z[i]), float(delta[i]), float(1 / fq[i]), int(nn[i])
        if lab == "b":
            out["k_b"] = int(round(float(in_ecl(tc, fq[i:i + 1], T0, phi_e, dur)[0] @ fc))) if Nc else 0
            m = in_ecl(t, fq[i:i + 1], T0, phi_e, dur)[0] & cov
            d = pd.DataFrame({"s": ser[m], "f": faint[m]}).groupby("s")["f"].agg(["size", "mean"])
            out["ns_b"] = int(((d["size"] >= 2) & (d["mean"] >= 0.5)).sum())
        else:
            out["off_m"] = float(off[i])
            m = in_ecl(t, fq[i:i + 1], T0, phi_e, dur)[0] & det
            if np.isfinite(off[i]) and off[i] > 0:
                d = pd.DataFrame({"s": ser[m], "r": r[m]}).groupby("s")["r"].agg(["size", "mean"])
                out["ns_m"] = int(((d["size"] >= 2) & (d["mean"] >= 0.5 * off[i])).sum())
            else:
                out["ns_m"] = 0
    out["mad_s"] = float(s)
    return out


def is_train(name):
    return zlib.crc32(name.encode()) % 2 == 0


def inject_job(args):
    name, seed, eph = args
    rng = np.random.default_rng(seed)
    c, ref = load_control(name)
    rows = []
    T0, P0, phi_e, dur = eph["T0"], eph["P0"], eph["phi_e"], eph["dur"]
    t, *rest = prep(c, ref)
    if len(t) < 60:
        return rows
    base = {"id": name, "ref": ref, "src": eph["id"], "P0": P0, "dur": dur, "n_use": len(t)}
    rows.append({**base, "depth": 0.0, "delta_true": np.nan, **scan(t, *rest, T0, P0, phi_e, dur)})
    D = T0 - t.min()
    tj = c.jd.values - JD_GAIA
    for depth in DEPTHS:
        dt = rng.uniform(-0.45, 0.45)
        fq = 1.0 / P0 + dt / D
        x = (tj - T0) * fq - phi_e
        ci = inject_box(c, np.abs(x - np.rint(x)) < dur / 2, depth)
        p = prep(ci, ref)
        xu = (p[0] - T0) * fq - phi_e
        inside = np.abs(xu - np.rint(xu)) < dur / 2
        rows.append({**base, "depth": depth, "delta_true": dt, "n_in_true": int(inside.sum()),
                     "n_det_in_true": int((inside & p[3]).sum()), **scan(*p, T0, P0, phi_e, dur)})
    return rows


def run_inject(a):
    od = DATA / "clean" / f"ebinj_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    eph = ephem_table()
    s = pd.read_parquet(DATA / "clean" / "summary_v1_2026-12-04.parquet")
    ua = s[(s.n_det_good >= 50) & (s.n_decades5 >= 4) & (s.error.fillna("") == "")].id
    eph = eph[eph.id.isin(ua)].reset_index(drop=True)
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    use = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    names = [nm for nm in use["id"] if not is_train(nm)]
    if a.limit:
        names = names[:a.limit]
    rng = np.random.default_rng(SEED)
    pick = eph.iloc[rng.integers(0, len(eph), len(names))][["id", "T0", "P0", "phi_e", "dur"]].to_dict("records")
    jobs = [(nm, SEED + 3000 + i, e) for i, (nm, e) in enumerate(zip(names, pick))]
    print(f"{len(jobs):,} held-out controls, fake ephemerides from {len(eph):,} usable A1 stars", flush=True)
    od.mkdir(parents=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rr in enumerate(ex.map(inject_job, jobs, chunksize=8)):
            rows.extend(rr)
            if (i + 1) % 300 == 0:
                print(f"  {i + 1:,} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(od / "runs.parquet", index=False)
    inject_report(od, d)


def inject_report(od, d):
    null, inj = d[d.depth == 0], d[d.depth > 0].copy()
    rep = {"n_controls": int(null.id.nunique())}
    for lab in ("b", "m"):
        z1 = null[f"z_{lab}"]
        z2 = null[f"z_{lab}"].where(null[f"ns_{lab}"] >= 2, -np.inf)
        thr1, thr2 = float(z1.quantile(0.99)), float(np.quantile(z2, 0.99))
        ok = np.abs(inj[f"delta_{lab}"] - inj.delta_true) <= inj.dur / 2
        inj[f"rec_{lab}"] = ok & (inj[f"z_{lab}"] >= thr2) & (inj[f"ns_{lab}"] >= 2)
        rep[lab] = {"null_median": float(z1.median()), "thr_far_1pct": thr1, "thr_far_1pct_2series": thr2,
                    "thr_far_0.5pct_2series": float(np.quantile(z2, 0.995)),
                    "recovery_by_depth": inj.groupby("depth")[f"rec_{lab}"].mean().round(3).to_dict()}
    tb = float(np.quantile(null.z_b.where(null.ns_b >= 2, -np.inf), 0.995))
    tm = float(np.quantile(null.z_m.where(null.ns_m >= 2, -np.inf), 0.995))
    pb = (null.z_b >= tb) & (null.ns_b >= 2)
    pm = (null.z_m >= tm) & (null.ns_m >= 2)
    inj["rec_either"] = ((np.abs(inj.delta_b - inj.delta_true) <= inj.dur / 2) & (inj.z_b >= tb) & (inj.ns_b >= 2)) | \
                        ((np.abs(inj.delta_m - inj.delta_true) <= inj.dur / 2) & (inj.z_m >= tm) & (inj.ns_m >= 2))
    inj["nb_det"] = pd.cut(inj.n_det_in_true, [-1, 4, 9, 19, 39, 100000])
    rep["either"] = {"thr_b": tb, "thr_m": tm, "null_pass_frac": float((pb | pm).mean()),
                     "recovery_by_depth": inj.groupby("depth").rec_either.mean().round(3).to_dict(),
                     "recovery_by_depth_and_det_in_eclipse": {str(k): {str(i): x for i, x in v.items()} for k, v in inj.pivot_table(
                         index="nb_det", columns="depth", values="rec_either", aggfunc="mean", observed=True).round(3).to_dict().items()},
                     "frac_inj_with_5plus_det_in_eclipse": float((inj.n_det_in_true >= 5).mean())}
    inj.assign(nb_det=inj.nb_det.astype(str)).to_parquet(od / "inj_scored.parquet", index=False)
    with open(od / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))
    print(f"-> {od}")


def search_job(args):
    name, eph = args
    try:
        c, ref = load_control(name)
    except Exception as e:
        return {"id": name, "error": str(e)[:120]}
    p = prep(c, ref)
    if len(p[0]) < 60:
        return {"id": name, "error": "under 60 usable rows"}
    return {"id": name, "error": "", "ref": ref, "n_use": len(p[0]),
            **scan(*p, eph["T0"], eph["P0"], eph["phi_e"], eph["dur"])}


def fold_plot(r, rank, od, eph):
    c, ref = load_control(r.id)
    u = c[c.use]
    t = u.jd.values - JD_GAIA
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (lab, P) in zip(axs[:2], (("b", r.P_b), ("m", r.P_m))):
        x = ((t - eph.T0) / P - eph.phi_e + 0.5) % 1 - 0.5
        d, nd = u.det.values, ~u.det.values & (u.lim.values >= ref + COVER)
        ax.plot(x[nd], u.lim.values[nd], "v", ms=2, color="0.75")
        ax.plot(x[d], u.mag.values[d], ".", ms=2, color="k")
        ax.axvspan(-eph.dur / 2, eph.dur / 2, color="C3", alpha=0.15)
        w = max(4 * eph.dur, 0.05)
        ax.set_xlim(-w, w)
        ax.set_ylim(ref + 2.5, ref - 1.0)
        ax.set_title(f"fold at P_{lab} {P:.5f} d: z_{lab} {getattr(r, 'z_' + lab):.1f}", fontsize=7)
        ax.tick_params(labelsize=6)
    x = ((t - eph.T0) / r.P_m - eph.phi_e + 0.5) % 1 - 0.5
    ine = np.abs(x) < eph.dur / 2
    axs[2].plot(u.year.values[~ine & u.det.values], u.mag.values[~ine & u.det.values], ".", ms=1.5, color="0.6")
    axs[2].plot(u.year.values[ine & u.det.values], u.mag.values[ine & u.det.values], "o", ms=2.5, color="C3")
    axs[2].set_ylim(ref + 2.5, ref - 1.0)
    axs[2].tick_params(labelsize=6)
    axs[2].set_title("year: red = in eclipse at P_m", fontsize=7)
    fig.suptitle(f"#{rank} {r.id}  Gaia P {eph.P0:.5f} d, dur {eph.dur:.3f}, depth G {eph.depth_gaia:.2f}  "
                 f"off_m {r.off_m:.2f}  ns_b {r.ns_b} ns_m {r.ns_m}", fontsize=8)
    fig.tight_layout()
    fig.savefig(od / f"{rank:03d}_{r.id}.png", dpi=110)
    plt.close(fig)


def run_search(a):
    od = DATA / "search" / f"eb_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    rep_inj = json.loads((DATA / "clean" / f"ebinj_{a.inj_tag}" / "report.json").read_text())
    tb, tm = rep_inj["either"]["thr_b"], rep_inj["either"]["thr_m"]
    eph = ephem_table()
    s = pd.read_parquet(DATA / "clean" / "summary_v1_2026-12-04.parquet")
    ua = s[(s.n_det_good >= 50) & (s.n_decades5 >= 4) & (s.error.fillna("") == "")].id
    eph = eph[eph.id.isin(ua)].set_index("id")
    jobs = [(i, e) for i, e in eph[["T0", "P0", "phi_e", "dur"]].to_dict("index").items()]
    print(f"{len(jobs):,} usable Tier A1 stars with an ephemeris; thresholds z_b {tb:.2f}, z_m {tm:.2f}", flush=True)
    od.mkdir(parents=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rr in enumerate(ex.map(search_job, jobs, chunksize=8)):
            rows.append(rr)
            if (i + 1) % 300 == 0:
                print(f"  {i + 1:,} done", flush=True)
    st = pd.DataFrame(rows).merge(eph[["ra", "dec", "P0", "dur", "depth_gaia", "g_median", "model_type", "T0", "phi_e"]],
                                  left_on="id", right_index=True, how="left")
    st["pass_b"] = (st.z_b >= tb) & (st.ns_b >= 2)
    st["pass_m"] = (st.z_m >= tm) & (st.ns_m >= 2)
    st["score"] = np.maximum(st.z_b / tb, st.z_m / tm)
    st.to_parquet(od / "stars.parquet", index=False)
    ok = st[st.error == ""]
    cand = ok[ok.pass_b | ok.pass_m].sort_values("score", ascending=False).reset_index(drop=True)
    cand.index += 1
    cand.round(5).to_csv(od / "candidates.csv", index_label="rank")
    rep = {"n_searched": len(ok), "n_errors": int((st.error != "").sum()), "thr_b": tb, "thr_m": tm,
           "n_pass": len(cand), "n_pass_b": int(cand.pass_b.sum()), "n_pass_m": int(cand.pass_m.sum()),
           "expected_false_pass": rep_inj["either"]["null_pass_frac"] * len(ok)}
    with open(od / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))
    show = ["id", "score", "z_b", "ns_b", "n_b", "k_b", "z_m", "ns_m", "n_m", "off_m", "P0", "P_m", "dur", "depth_gaia", "g_median"]
    print(cand[show].head(60).round(3).to_string())
    dd = od / "diag"
    dd.mkdir()
    for rank, r in cand.head(a.n_plots).iterrows():
        fold_plot(r, rank, dd, r)
    print(f"-> {od}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inject", "inject-report", "search"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--inj-tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-plots", type=int, default=60)
    a = ap.parse_args()
    if a.mode == "inject-report":
        od = DATA / "clean" / f"ebinj_{a.tag}"
        if (od / "report.json").exists():
            sys.exit("report.json exists; outputs are never overwritten")
        inject_report(od, pd.read_parquet(od / "runs.parquet"))
    else:
        run_inject(a) if a.mode == "inject" else run_search(a)


if __name__ == "__main__":
    main()
