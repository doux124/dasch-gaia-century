import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc
from ml_eb import derive, star_arrays
from ml_eb_selfnull import window_z
from ml_rows import one_star
from eb_timing import ERAS, FLOOR, MIN_OUT, MIN_PLATE, N_BOOT, STEP, Z_PLATE, gaia_era, gaia_index, load_gaia, \
    window

JD0 = 2455197.5
ERR_SCALE = 2.36
NCHUNK = 8
NULL_EXCL = 2.0
REL = pathlib.Path.home() / "r1-gaia-data" / "paper" / "release_v7a_2026-12-15" / "eb_century_ephemerides.csv"


def line_fit(E, s, e):
    w = 1.0 / e ** 2
    Ebar = float((w * E).sum() / w.sum())
    x = E - Ebar
    A = np.vstack([np.ones_like(x), x]).T
    W = np.diag(w)
    cov = np.linalg.inv(A.T @ W @ A)
    a, b = cov @ A.T @ W @ s
    chi2 = float((((A @ np.array([a, b])) - s) ** 2 * w).sum())
    dof = len(E) - 2
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    return float(a), float(b), float(np.sqrt(cov[0, 0] * scale)), float(np.sqrt(cov[1, 1] * scale)), Ebar, chi2, dof


def zp(x, kind, D, dur, S, w=None):
    if w is None:
        w = np.ones(len(x))
    zs, ns = np.full(len(S), -np.inf), np.zeros(len(S))
    for a0 in range(0, len(S), 400):
        Sl = S[a0:a0 + 400]
        y = x[None, :] - Sl[:, None]
        d = y - np.rint(y)
        M = (np.abs(d) < dur / 2).astype(float)
        g = np.exp(-0.5 * (d / (dur / 4)) ** 2) * M
        n = M @ w
        N = w.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "bp":
                f, p = D["f"], D["p"]
                s = ((w * f).sum() - M @ (w * f) + 1) / ((w * p).sum() - M @ (w * p) + 1)
                Q = np.clip(s[:, None] * p[None, :], 1e-4, 0.999)
                gw = g * w[None, :]
                z = (gw @ f - (gw * Q).sum(1)) / np.sqrt(np.maximum((g * gw * Q * (1 - Q)).sum(1), 1e-6))
            else:
                v, a = D["v"], D["a"]
                c = g * (w * a)[None, :]
                C, CV, C2 = c.sum(1), c @ v, (g ** 2 * (w * a ** 2)[None, :]).sum(1)
                out = 1.0 - M
                Ao, AVo, A2o = out @ (w * a), out @ (w * a * v), out @ (w * a ** 2)
                z = (CV / C - AVo / Ao) / np.sqrt(C2 / C ** 2 + A2o / Ao ** 2)
        z = np.where((n >= MIN_PLATE) & (N - n >= MIN_OUT) & np.isfinite(z), z, -np.inf)
        zs[a0:a0 + 400], ns[a0:a0 + 400] = z, n
    return zs, ns


def circ(a):
    return np.abs(a - np.rint(a))


def era_shift(x, kind, D, dur, half, sep, rng):
    out = {"s": np.nan, "s_err": np.nan, "z": np.nan, "n_in": 0, "n_rows": len(x), "edge": False,
           "z_null_max": np.nan, "null_arc": np.nan, "pass_z": False, "pass_null": False}
    if len(x) < MIN_PLATE + MIN_OUT:
        return out
    nst = max(int(np.floor(half / (STEP * dur) + 1e-9)), 4)
    S = np.arange(-nst, nst + 1) * STEP * dur
    z, n = zp(x, kind, D, dur, S)
    i = int(np.argmax(z))
    out.update(z=float(z[i]), n_in=int(n[i]))
    if not np.isfinite(z[i]) or z[i] < Z_PLATE:
        return out
    tie = z >= z[i] - 1e-9
    out["edge"] = bool(tie[0] or tie[-1])
    if out["edge"]:
        return out
    out["pass_z"] = True
    sb = float(S[tie].mean())
    Phi = np.arange(-0.5, 0.5, STEP * dur)
    sec = sep if np.isfinite(sep) else 0.5
    ok = (circ(Phi - sb) >= NULL_EXCL * dur) & (circ(Phi - sb - sec) >= NULL_EXCL * dur)
    out["null_arc"] = float(ok.mean())
    if ok.mean() >= 2 * half:
        zn, _ = zp(x, kind, D, dur, Phi[ok])
        zn = zn[np.isfinite(zn)]
        if len(zn):
            out["z_null_max"] = float(zn.max())
            out["pass_null"] = bool(z[i] > zn.max())
    near = z >= np.sqrt(max(z[i] ** 2 - 1.0, 0.0))
    lo, hi = i, i
    while lo > 0 and near[lo - 1]:
        lo -= 1
    while hi < len(S) - 1 and near[hi + 1]:
        hi += 1
    best = []
    for _ in range(N_BOOT):
        zb, _ = zp(x, kind, D, dur, S, rng.poisson(1.0, len(x)).astype(float))
        if np.isfinite(zb).any():
            tb = zb >= zb.max() - 1e-9
            best.append(S[tb].mean())
    if len(best) < 20:
        out["pass_z"] = False
        return out
    best = np.array(best)
    err = max(1.4826 * np.median(np.abs(best - np.median(best))), (S[hi] - S[lo]) / 2, FLOOR * dur)
    out.update(s=sb, s_err=float(err))
    return out


def era_data(S, kind):
    cov, faint, det, r, sig, e = derive(S)
    if kind == "bp":
        return cov, {"f": faint[cov].astype(float), "p": S["p"][cov]}
    return det, {"e": e[det], "a": 1.0 / sig[det]}


def job(task):
    r, rows_pred = task
    rec = {"id": r["id"], "kind": r["kind"]}
    rows, st = one_star((int(r["sid"]), r["id"]))
    if rows is None:
        return {**rec, "err": f"one_star: {st.get('err')}"}, []
    pr = rows_pred
    al = {"n_rows": len(rows), "n_pred": len(pr), "ref_rows": st["ref"], "ref_table": r["ref"]}
    al["len_ok"] = len(rows) == len(pr)
    if not al["len_ok"]:
        return {**rec, **al, "err": "row count"}, []
    T0, P0, phi_e, dur = r["T0"], r["P0"], r["phi_e"], r["dur"]
    best = None
    for lab, rr in (("native", rows), ("asc", rows.sort_values(["series", "plate", "exp"], kind="stable")
                                      .sort_values("jd", kind="stable")),
                    ("desc", rows.sort_values(["series", "plate", "exp"], ascending=False, kind="stable")
                     .sort_values("jd", kind="stable"))):
        rr = rr.reset_index(drop=True)
        if not np.array_equal(rr.jd.values, rows.jd.values):
            continue
        det_ok = bool(np.array_equal(np.isnan(pr["q16"].values), ~rr.det.values))
        g = pd.concat([rr, pr.reset_index(drop=True)], axis=1).sort_values("jd", kind="stable")
        S_ = star_arrays(g.reset_index(drop=True), r["ref"])
        D = T0 - S_["t"].min()
        fq_ = {k: 1.0 / P0 + (r[f"d_{k}"] if np.isfinite(r[f"d_{k}"]) else 0.0) / D for k in ("b", "bp", "m", "mp")}
        W = window_z(S_, fq_, T0, np.array([phi_e]), dur)
        dz = {k: float(W[k][0] - r[f"z_{k}"]) if np.isfinite(r[f"z_{k}"]) and r[f"z_{k}"] > -1e9 else np.nan
              for k in ("bp", "mp")}
        m = np.nanmax(np.abs(list(dz.values())))
        if det_ok and (best is None or m < best[0]):
            best = (m, lab, S_, fq_, dz)
    al["n_ties"] = int(rows.jd.duplicated(keep=False).sum())
    if best is None:
        return {**rec, **al, "err": "detection pattern"}, []
    m, al["tie_order"], S, fq, dz = best
    al.update(dz_bp=dz["bp"], dz_mp=dz["mp"])
    zk = abs(r[f"z_{r['kind']}"])
    al["scan_ok"] = bool(m <= max(0.5, 0.03 * zk))
    rec.update(al)
    if not al["scan_ok"]:
        return {**rec, "err": "scan not reproduced"}, []
    kind = r["kind"]
    P = 1.0 / fq[kind]
    half = window(dur, r["gap"])
    rng = np.random.default_rng(int(r["id"][5:]) % 2**32)
    use, V = era_data(S, kind)
    t = S["t"][use]
    yr = 2010.0 + t / 365.25
    x = (t - T0) / P - phi_e
    eras = []
    for lab, a, b in ERAS:
        e = (yr >= a) & (yr < b)
        D_ = {k: v[e] for k, v in V.items()}
        if kind == "mp":
            ee, aa = D_["e"], D_["a"]
            u = ee * aa
            kap = 1.4826 * np.median(np.abs(u - np.median(u))) if len(u) else np.nan
            D_["v"] = np.clip(u / kap, -4.0, 6.0) if kap > 0 else np.zeros_like(u)
        res = era_shift(x[e], kind, D_, dur, half, r["sep"], rng)
        eras.append({"era": lab, "E": float(x[e].mean()) if e.any() else np.nan,
                     "year": float(yr[e].mean()) if e.any() else np.nan, **res})
    ge = gaia_era(load_gaia(GIDX, int(r["id"][5:])), T0, P, phi_e, dur, half, rng)
    ge.update(pass_z=bool(np.isfinite(ge["s"])), pass_null=bool(np.isfinite(ge["s"])))
    eras.append(ge)
    for e in eras:
        e.update(id=r["id"], P=P, kind=kind)
    rec.update(P=P, err="")
    return rec, eras


GIDX = {}


def init():
    GIDX.update(gaia_index())


def century(er, st):
    rows = []
    for r in st.itertuples():
        e = er[(er.id == r.id) & er.pass_z & er.pass_null & np.isfinite(er.s) & np.isfinite(er.s_err)]
        e = e.sort_values("year")
        rec = {"id": r.id, "kind": r.kind, "P_search": r.P, "n_eras": len(e), "eras_used": "".join(e.era),
               "n_plate_eras": int((e.era != "G").sum()),
               "year_first": e.year.min() if len(e) else np.nan, "year_last": e.year.max() if len(e) else np.nan,
               **{c: np.nan for c in ("P_cent", "P_cent_err_formal", "P_cent_err", "Tmin_bjd", "Tmin_err",
                                      "chi2_line", "dof_line", "oc_range_d")}}
        if len(e) >= 2:
            A, B, sa, sb, Ebar, chi2, dof = line_fit(e.E.values, e.s.values, e.s_err.values)
            k = int(np.rint(Ebar))
            P = r.P
            tmin = r.T0 + (k + r.phi_e + A + B * (k - Ebar)) * P
            rec.update(P_cent=P * (1 + B), P_cent_err_formal=P * sb, P_cent_err=P * sb * ERR_SCALE,
                       Tmin_bjd=JD0 + tmin, Tmin_err=P * np.hypot(sa, sb * (k - Ebar)) * ERR_SCALE, chi2_line=chi2,
                       dof_line=dof, oc_range_d=float((e.s.max() - e.s.min()) * P))
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ed = mc.ML / "eb_v2"
    od = ed / f"timing_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")

    fl = pd.read_csv(ed / "masknull_v1" / "targets_tc_v1.csv")
    fl["new"] = fl.pass_plate & ~fl.pass_paper & fl.pass_plate_tc
    thr = json.loads((ed / "masknull_v1" / "eval_v1" / "report.json").read_text())["masked"]["ALL"]["plate"]["thr_tc"]
    t = pd.read_parquet(ed / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(ed.glob("scan_*.parquet"))], ignore_index=True)
    tg = t[t.set == "target"].merge(s[s.error.fillna("") == ""], on="task").merge(fl, on="id")
    tg = tg[tg.pass_plate_tc].copy()
    rb = tg.z_bp / thr[0] * ((tg.z_bp >= thr[0]) & (tg.ns_bp >= 2))
    rm = tg.z_mp / thr[1] * ((tg.z_mp >= thr[1]) & (tg.ns_mp >= 2))
    tg["kind"] = np.where(rm > rb, "mp", "bp")
    sec = pd.read_parquet(mc.GAIA / "tier_a1_2026-12-02.parquet",
                          columns=["SOURCE_ID", "derived_primary_ecl_phase", "derived_secondary_ecl_phase"])
    sep = ((sec.derived_secondary_ecl_phase - sec.derived_primary_ecl_phase) % 1.0).values
    sep = pd.Series(sep, index="gdr4_" + sec.SOURCE_ID.astype(str))
    tg["sep"] = sep.reindex(tg.id).values
    tg["gap"] = np.minimum(tg.sep, 1 - tg.sep)
    stars = pd.read_parquet(mc.ML / "rows_v1" / "stars.parquet").sort_values("sid").reset_index(drop=True)
    assert (stars.sid.values == np.arange(len(stars))).all()
    tg["ref"] = stars.ref.values[tg.sid.values]
    tg = tg.sort_values(["new", "sid"], ascending=[False, True]).reset_index(drop=True)
    if a.limit:
        tg = tg.head(a.limit)
    print(f"{len(tg)} plate-model tc passes ({int(tg.new.sum())} plate-only); kinds {tg.kind.value_counts().to_dict()}",
          flush=True)

    nk = stars.n_keep.fillna(0).astype(int).where(stars.err.fillna("x") == "", 0).values
    chunk, off = np.zeros(len(stars), int), np.zeros(len(stars), int)
    for k, idx in enumerate(np.array_split(np.arange(len(stars)), NCHUNK)):
        chunk[idx] = k
        off[idx] = np.concatenate([[0], np.cumsum(nk[idx])[:-1]])
    sizes = [pq.ParquetFile(mc.ML / "plate_v2" / f"pred_{k:03d}.parquet").metadata.num_rows for k in range(NCHUNK)]
    assert sizes == [int(nk[i].sum()) for i in np.array_split(np.arange(len(stars)), NCHUNK)], "chunk sizes"
    jobs = []
    for k in sorted(set(chunk[tg.sid.values])):
        pr = pd.read_parquet(mc.ML / "plate_v2" / f"pred_{k:03d}.parquet")
        for r in tg[chunk[tg.sid.values] == k].to_dict("records"):
            o, n = off[r["sid"]], nk[r["sid"]]
            jobs.append((r, pr.iloc[o:o + n].reset_index(drop=True)))
    od.mkdir(parents=True)
    recs, eras = [], []
    with ProcessPoolExecutor(a.workers, initializer=init) as ex:
        for i, (rec, er) in enumerate(ex.map(job, jobs, chunksize=1)):
            recs.append(rec)
            eras += er
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    al = pd.DataFrame(recs).merge(tg[["id", "new", "sid"]], on="id")
    al.to_csv(od / "align.csv", index=False)
    er = pd.DataFrame(eras)
    er.to_parquet(od / "eras.parquet", index=False)
    ok = al[al.err == ""]
    st = ok[["id", "kind", "P"]].merge(tg[["id", "T0", "phi_e", "dur", "new", "z_bp", "z_mp"]], on="id")
    cen = century(er, st).merge(tg[["id", "new", "dur", "z_bp", "z_mp"]], on="id")
    fe = pd.read_parquet(mc.GAIA / "tier_a1_freq_err_2026-12-11.parquet")
    fe["id"] = "gdr4_" + fe.source_id.astype(str)
    cen = cen.merge(fe[["id", "frequency", "frequency_error"]], on="id", how="left")
    cen["P_gaia"] = 1.0 / cen.frequency
    cen["P_gaia_err"] = cen.frequency_error / cen.frequency ** 2
    cen["z_P"] = (cen.P_cent - cen.P_gaia) / np.hypot(cen.P_cent_err, cen.P_gaia_err)
    cen.to_csv(od / "stars.csv", index=False)

    rel = pd.read_csv(REL)
    rel["id"] = "gdr4_" + rel.gaia_dr4_source_id.astype(str)
    cmp_ = cen.merge(rel[["id", "p_century_d", "p_century_err_d", "tmin_hjd_bjd", "tmin_err_d", "eras"]], on="id")
    cmp_ = cmp_[np.isfinite(cmp_.P_cent) & np.isfinite(cmp_.p_century_d)].copy()
    cmp_["dP"] = cmp_.P_cent - cmp_.p_century_d
    cmp_["zdP"] = cmp_.dP / np.hypot(cmp_.P_cent_err, cmp_.p_century_err_d)
    cmp_.to_csv(od / "compare.csv", index=False)

    def summ(c):
        return {"n": int(len(c)), "n_century": int(np.isfinite(c.P_cent).sum()),
                "eras_used": c.eras_used.value_counts().to_dict(),
                "median_dur_frac_err": float(np.nanmedian(c.P_cent_err / c.P_cent)) if len(c) else None,
                "z_P_abs_lt2": int((np.abs(c.z_P) < 2).sum()), "z_P_finite": int(np.isfinite(c.z_P).sum())}
    pe = er[er.era != "G"]
    rep = {"n_targets": int(len(tg)), "n_aligned": int(len(ok)), "align_fail": al[al.err != ""].id.tolist(),
           "max_abs_dz": float(np.nanmax(np.abs(ok[["dz_bp", "dz_mp"]].values))),
           "tie_order": ok.tie_order.value_counts().to_dict(),
           "plate_eras": {"n": int(len(pe)), "pass_z": int(pe.pass_z.sum()), "pass_z_and_null": int(
               (pe.pass_z & pe.pass_null).sum()), "pass_z_no_null_arc": int((pe.pass_z & ~np.isfinite(
                   pe.z_null_max)).sum())},
           "g_eras": int(np.isfinite(er[er.era == "G"].s).sum()),
           "all": summ(cen), "plate_only_new": summ(cen[cen.new]),
           "compare_catalogue": {"n": int(len(cmp_)), "median_abs_dP_over_P": float(np.median(np.abs(cmp_.dP)
                                                                                           / cmp_.p_century_d)),
                                 "abs_z_lt1": int((np.abs(cmp_.zdP) < 1).sum()),
                                 "abs_z_lt2": int((np.abs(cmp_.zdP) < 2).sum()),
                                 "abs_z_lt3": int((np.abs(cmp_.zdP) < 3).sum())}}
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print(f"-> {od}")


if __name__ == "__main__":
    main()
