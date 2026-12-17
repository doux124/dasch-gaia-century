import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_common as mc
from dasch_clean import A_SOFT, clean, read_raw

SOFT_BITS = (14, 20, 23, 26, 28, 30)
HARD_WHY = ("blend_c", "blend_bc", "suspected_defect", "bflags", "local_bin_reject", "large_error", "high_background",
            "bad_plate", "large_iso_rms", "large_local_rms")


def one_star(args):
    sid, name = args
    path = mc.DATA / "lc" / f"{name}.csv.gz"
    if not path.exists():
        return None, {"sid": sid, "err": "no file"}
    try:
        d = read_raw(path)
        c0 = clean(d, 99.0)
        good = c0[c0.use & c0.det & ~c0.near_lim]
        if len(good) < 5:
            return None, {"sid": sid, "err": "under 5 good detections"}
        ref = float(good.mag.median())
        c = clean(d, ref)
    except Exception as e:
        return None, {"sid": sid, "err": str(e)[:100]}
    det_all = c[c.det]
    st = {"sid": sid, "err": "", "ref": ref, "n_rows_all": len(c), "n_det_all": len(det_all)}
    nd = max(len(det_all), 1)
    for w in HARD_WHY:
        st[f"rej_{w}"] = float((det_all.why == w).sum() / nd)
    u = c[c.use.values]
    ud = u[u.det]
    af = ud.aflags.fillna(0).astype(np.int64).to_numpy()
    for b in SOFT_BITS:
        st[f"soft_{b}"] = float(((af >> b) & 1).mean()) if len(af) else np.nan
    st["near_lim_frac"] = float(ud.near_lim.mean()) if len(ud) else np.nan
    st["med_err"] = float(ud.err.median()) if len(ud) else np.nan
    keep = u.det.values | (u.lim.values >= ref - 1.0)
    u = u[keep]
    rows = pd.DataFrame({
        "sid": np.full(len(u), sid, np.int32),
        "jd": u.jd.values,
        "series": u.series.astype(str).values,
        "plate": u.plate.astype(np.int32).values,
        "exp": u.exp.fillna(0).astype(np.int16).values,
        "lim": u.lim.astype(np.float32).values,
        "det": u.det.values,
        "mag": u.mag.astype(np.float32).values,
        "err": u.err.astype(np.float32).values,
        "strict": u.strict.values,
        "near_lim": u.near_lim.values,
        "cdist": u.center_dist.astype(np.float32).values,
        "soft": (u.aflags.fillna(0).astype(np.int64).values & A_SOFT).astype(np.int64),
    })
    st["n_keep"] = len(rows)
    return rows, st


def run_chunk(a):
    od = mc.ML / f"rows_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    fr, fs = od / f"rows_{a.k:03d}.parquet", od / f"stars_{a.k:03d}.parquet"
    if fr.exists():
        sys.exit(f"{fr} exists")
    stars = mc.star_table()
    stars = stars[stars.has_plates].reset_index(drop=True)
    idx = np.array_split(np.arange(len(stars)), a.n)[a.k]
    jobs = [(int(i), stars.id.iat[i]) for i in idx]
    rows, stats = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for r, s in ex.map(one_star, jobs, chunksize=4):
            stats.append(s)
            if r is not None:
                rows.append(r)
    pd.concat(rows, ignore_index=True).to_parquet(fr, index=False)
    pd.DataFrame(stats).to_parquet(fs, index=False)
    print(f"chunk {a.k}: {len(jobs)} stars, {sum(len(r) for r in rows):,} rows -> {fr}", flush=True)


def run_merge(a):
    od = mc.ML / f"rows_{a.tag}"
    stars = mc.star_table()
    stars = stars[stars.has_plates].reset_index(drop=True)
    stars["sid"] = np.arange(len(stars), dtype=np.int32)
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("stars_*.parquet"))], ignore_index=True)
    out = stars.merge(s, on="sid", how="left")
    if (od / "stars.parquet").exists():
        sys.exit("stars.parquet exists")
    out.to_parquet(od / "stars.parquet", index=False)
    print(out.groupby("tier").agg(n=("id", "size"), ok=("err", lambda x: (x == "").sum()),
                                  usable=("usable", "sum"), rows=("n_keep", "sum")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["chunk", "merge"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--k", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    run_chunk(a) if a.mode == "chunk" else run_merge(a)


if __name__ == "__main__":
    main()
