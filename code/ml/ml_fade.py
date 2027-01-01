import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_common as mc

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

SE_DURS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
SE_CENS = np.arange(1885.0, 1995.0, 0.25)
INJ_DEPTHS = (0.5, 0.75, 1.0, 1.5, 2.5)
INJ_DURS = (0.5, 1.0, 2.0, 4.0)
G = {}


def covered(g, ref, mag=None, det=None):
    mag = g.mag.values.astype(float) if mag is None else mag
    det = g.det.values if det is None else det
    m = g.lim.values >= ref + mc.COVER
    y = 1900.0 + (g.jd.values[m] - mc.JD_1900) / 365.25
    o = np.argsort(y, kind="stable")
    f = (~det[m]) | (mag[m] > ref + mc.FADE)
    p = np.clip(g.p_faint.values[m].astype(float), 1e-4, 0.9999)
    return y[o], f[o], p[o], g.series.astype(str).values[m][o]


def n_series(y, f, ser, cen, dur):
    if not np.isfinite(cen):
        return 0
    m = np.abs(y - cen) <= dur / 2
    if not m.any():
        return 0
    d = pd.DataFrame({"s": ser[m], "f": f[m]}).groupby("s")["f"].agg(["size", "mean"])
    return int(((d["size"] >= 2) & (d["mean"] >= 0.5)).sum())


def best_windows(y, f, p, ser):
    cf = np.concatenate([[0.0], np.cumsum(f.astype(float))])
    cp = np.concatenate([[0.0], np.cumsum(p)])
    cp2 = np.concatenate([[0.0], np.cumsum(p * p)])
    n, ft, pt = len(y), cf[-1], cp[-1]
    out = {}
    best = {"v1": (-np.inf, np.nan, np.nan, 0, 0), "bp": (-np.inf, np.nan, np.nan, 0, 0)}
    for dur in SE_DURS:
        lo = np.searchsorted(y, SE_CENS - dur / 2, "left")
        hi = np.searchsorted(y, SE_CENS + dur / 2, "right")
        n_in = hi - lo
        k = cf[hi] - cf[lo]
        n_out = n - n_in
        bad = (n_in < 10) | (n_out < 50)
        with np.errstate(divide="ignore", invalid="ignore"):
            p0 = (ft - k + 1) / (n_out + 2)
            z1 = (k - n_in * p0) / np.sqrt(n_in * p0 * (1 - p0))
            P, P2 = cp[hi] - cp[lo], cp2[hi] - cp2[lo]
            s = (ft - k + 1) / (pt - P + 1)
            mu = s * P
            var = np.maximum(s * P - s * s * P2, 0.05 * mu)
            z2 = (k - mu) / np.sqrt(var)
        for key, z in (("v1", z1), ("bp", z2)):
            z = np.where(bad, -np.inf, z)
            i = int(np.argmax(z))
            if z[i] > best[key][0]:
                best[key] = (float(z[i]), float(SE_CENS[i]), dur, int(n_in[i]), int(k[i]))
    for key, (z, cen, dur, nin, k) in best.items():
        out.update({f"z_{key}": z, f"cen_{key}": cen, f"dur_{key}": dur, f"nin_{key}": nin, f"k_{key}": k,
                    f"ns_{key}": n_series(y, f, ser, cen, dur)})
    return out


def star_job(args):
    sid, ref, kind, idx = args
    g = G["rows"].get(int(sid))
    if g is None or not np.isfinite(ref):
        return []
    recs = []
    y, f, p, ser = covered(g, ref)
    if len(y) < 60:
        return []
    recs.append({"sid": sid, "kind": kind, "depth": 0.0, "dur_inj": np.nan, "cen_inj": np.nan, "rep": -1,
                 "n_inside": 0, **best_windows(y, f, p, ser)})
    if kind != "control":
        return recs
    yr = 1900.0 + (g.jd.values - mc.JD_1900) / 365.25
    yr0, yr1 = yr.min(), yr.max()
    mag0, det0, lim = g.mag.values.astype(float), g.det.values, g.lim.values.astype(float)
    for rep in range(G["reps"]):
        rng = np.random.default_rng(SEED + 100_000 * rep + idx)
        for depth in INJ_DEPTHS:
            for dur in INJ_DURS:
                cen = rng.uniform(max(1890.0, yr0), min(1985.0, yr1))
                m = (np.abs(yr - cen) <= dur / 2) & det0
                newmag = mag0 + np.where(m, depth, 0.0)
                gone = m & ~(newmag <= lim)
                det = det0 & ~gone
                yy, ff, pp, ss = covered(g, ref, np.where(gone, np.nan, newmag), det)
                recs.append({"sid": sid, "kind": kind, "depth": depth, "dur_inj": dur, "cen_inj": cen, "rep": rep,
                             "n_inside": int((np.abs(yy - cen) <= dur / 2).sum()), **best_windows(yy, ff, pp, ss)})
    return recs


def run_scan(a, od):
    from ml_eb import load_rows
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    ok = stars.usable & (stars.err == "")
    ctl = stars[ok & (stars.tier == "D") & ~stars.train].sort_values("sid")
    tgt = stars[ok & (stars.tier == "A2")].sort_values("sid")
    jobs = [(int(s), float(r), "control", i) for i, (s, r) in enumerate(zip(ctl.sid, ctl.ref))]
    jobs += [(int(s), float(r), "A2", i) for i, (s, r) in enumerate(zip(tgt.sid, tgt.ref))]
    jobs = jobs[a.part::a.nparts]
    if a.limit:
        jobs = [j for j in jobs if j[2] == "control"][:a.limit] + [j for j in jobs if j[2] == "A2"][:a.limit]
    fo = od / f"res_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    G["rows"] = load_rows([j[0] for j in jobs], a.rows_tag, a.plate_tag)
    G["reps"] = a.reps
    print(f"part {a.part}: {len(jobs)} stars", flush=True)
    recs = []
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork"))
        it = ex.map(star_job, jobs, chunksize=4)
    else:
        ex, it = None, map(star_job, jobs)
    for i, r in enumerate(it):
        recs.extend(r)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} stars", flush=True)
    if ex is not None:
        ex.shutdown()
    pd.DataFrame(recs).to_parquet(fo, index=False)
    print(f"-> {fo}", flush=True)


def run_report(a, od):
    d = pd.concat([pd.read_parquet(x) for x in sorted(od.glob("res_*.parquet"))], ignore_index=True)
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")[["sid", "id"]]
    d = d.merge(stars, on="sid", how="left")
    null = d[(d.kind == "control") & (d.depth == 0)]
    inj = d[(d.kind == "control") & (d.depth > 0)].copy()
    tg = d[d.kind == "A2"].copy()
    rep = {"n_null": int(len(null)), "n_inj": int(len(inj)), "n_A2": int(len(tg))}
    inj["nb"] = pd.cut(inj.n_inside, [-1, 9, 19, 39, 79, 100000], labels=["<10", "10-19", "20-39", "40-79", ">=80"])
    rec_tab = []
    for key in ("v1", "bp"):
        z2 = null[f"z_{key}"].where(null[f"ns_{key}"] >= 2, -np.inf)
        thr = float(np.quantile(z2, 0.99))
        hi = null[(null[f"z_{key}"] >= thr) & (null[f"ns_{key}"] >= 2)]
        inj[f"rec_{key}"] = ((np.abs(inj[f"cen_{key}"] - inj.cen_inj) <= (inj.dur_inj + inj[f"dur_{key}"]) / 2)
                             & (inj[f"z_{key}"] >= thr) & (inj[f"ns_{key}"] >= 2))
        tg[f"pass_{key}"] = (tg[f"z_{key}"] >= thr) & (tg[f"ns_{key}"] >= 2)
        r = {"thr_far_1pct_2series": thr, "null_median": float(null[f"z_{key}"].median()),
             "false_alarm_decades": (hi[f"cen_{key}"] // 10 * 10).value_counts().sort_index().to_dict(),
             "recovery_depth_ge1_by_plates_inside": inj[inj.depth >= 1].groupby("nb", observed=True)[f"rec_{key}"]
             .mean().round(3).to_dict(),
             "recovery_by_depth": inj.groupby("depth")[f"rec_{key}"].mean().round(3).to_dict(),
             "A2_pass": int(tg[f"pass_{key}"].sum()), "A2_expected_false": 0.01 * len(tg)}
        rep[key] = r
        t = inj.groupby(["depth", "nb"], observed=True)[f"rec_{key}"].agg(["mean", "size"]).reset_index()
        t["score"] = key
        rec_tab.append(t)
    a2 = pd.read_parquet(mc.DATA / "search" / "a2_v1_2026-12-06" / "stars.parquet")
    scr = pd.read_csv(mc.DATA / "search" / "a2_v1_2026-12-06" / "screen.csv")
    tg = tg.merge(a2[["id", "z", "cen", "dur", "pass"]].rename(columns={"z": "z_paper", "cen": "cen_paper",
                                                                        "dur": "dur_paper", "pass": "pass_paper"}),
                  on="id", how="left")
    sb = scr[scr.best.astype(bool)][["id", "contra", "faint_det"]]
    tg = tg.merge(sb, on="id", how="left")
    tg["screen_keep"] = (tg.contra <= 0.1) & (tg.faint_det >= 0.05)
    rep["A2_repro"] = {"n_matched": int(tg.z_paper.notna().sum()),
                       "frac_z_equal_1e-6": float((np.abs(tg.z_v1 - tg.z_paper) < 1e-6).mean()),
                       "frac_z_within_0.1": float((np.abs(tg.z_v1 - tg.z_paper) < 0.1).mean()),
                       "median_abs_dz": float(np.nanmedian(np.abs(tg.z_v1 - tg.z_paper))),
                       "n_pass_paper": int(tg.pass_paper.fillna(False).astype(bool).sum()),
                       "n_screen_keep": int(tg.screen_keep.sum())}
    for key in ("v1", "bp"):
        rep[key]["A2_pass_and_screen_keep"] = int((tg[f"pass_{key}"] & tg.screen_keep).sum())
        rep[key]["A2_pass_and_screen_reject"] = int((tg[f"pass_{key}"] & tg.contra.notna() & ~tg.screen_keep).sum())
    rep["A2_pass_v1_not_bp"] = int((tg.pass_v1 & ~tg.pass_bp).sum())
    rep["A2_pass_bp_not_v1"] = int((tg.pass_bp & ~tg.pass_v1).sum())
    tg.to_csv(od / "targets.csv", index=False)
    pd.concat(rec_tab).to_csv(od / "recovery.csv", index=False)
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "report"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = mc.ML / f"fade_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    {"scan": run_scan, "report": run_report}[a.mode](a, od)


if __name__ == "__main__":
    main()
