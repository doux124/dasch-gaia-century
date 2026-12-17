import argparse
import multiprocessing
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc
from ml_eb import G, load_rows, scan, star_arrays

THR = {"b": 5.500730646689769, "m": 5.282293566535072, "bp": 8.559973196791514, "mp": 4.774853496664698}
SETS = ("target_null_r", "test_null_r")
KEYS = ("t", "lim", "det", "mag", "ser", "p", "q16", "q50", "q84")


def tracks_table(t, s):
    tg = t[t.set == "target"].merge(s, on="task")
    g = pd.read_parquet(mc.GAIA / "tier_a1_2026-12-02.parquet")
    g["id"] = "gdr4_" + g.SOURCE_ID.astype(str)
    g["ds"] = (g.derived_secondary_ecl_phase - g.derived_primary_ecl_phase) % 1.0
    tg = tg.merge(g[["id", "ds", "derived_secondary_ecl_duration"]], on="id", how="left")
    out = {}
    for _, r in tg.iterrows():
        dl = [float(r[f"d_{k}"]) for k in THR if r[f"z_{k}"] >= THR[k] and r[f"ns_{k}"] >= 2]
        ds = float(r.ds) if np.isfinite(r.ds) else np.nan
        dsec = float(r.derived_secondary_ecl_duration)
        out[r.id] = {"T0": r.T0, "P0": r.P0, "phi": r.phi_e, "dur": r.dur, "D": r.D_days, "deltas": sorted(set(dl)),
                     "ds": ds, "dur_sec": dsec if np.isfinite(dsec) and dsec > 0 else r.dur}
    return out


def mask_rows(tt, tr):
    m = np.zeros(len(tt), bool)
    for dl in tr["deltas"]:
        fq = 1.0 / tr["P0"] + dl / tr["D"]
        x = fq * (tt - tr["T0"]) - tr["phi"]
        m |= np.abs(x - np.rint(x)) < tr["dur"]
        if np.isfinite(tr["ds"]):
            x2 = x - tr["ds"]
            m |= np.abs(x2 - np.rint(x2)) < tr["dur_sec"]
    return m


def job(task):
    g = G["rows"].get(int(task["sid"]))
    if g is None:
        return None
    S = star_arrays(g, G["ref"][int(task["sid"])])
    if len(S["t"]) < 60:
        return None
    tr = G["tracks"].get(task["src"])
    m = mask_rows(S["t"], tr) if tr is not None else np.zeros(len(S["t"]), bool)
    S2 = {k: (S[k][~m] if k in KEYS else S[k]) for k in S}
    rec = {"task": int(task["task"]), "n_masked": int(m.sum()), "n_tracks": len(tr["deltas"]) if tr else 0}
    if len(S2["t"]) < 60:
        rec["error"] = "too few rows after mask"
        return rec
    try:
        out, _, _ = scan(S2, task["T0"], task["P0"], task["phi_e"], task["dur"], float(task["span"]))
    except Exception as ex:
        rec["error"] = str(ex)[:100]
        return rec
    rec["error"] = ""
    rec.update(out)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v2")
    ap.add_argument("--mtag", required=True)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    mo = od / f"masknull_{a.mtag}"
    mo.mkdir(exist_ok=True)
    fo = mo / f"part_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))])
    s = s[s.error.fillna("") == ""]
    G["tracks"] = tracks_table(t, s)
    t = t[t.set.isin(SETS) & t.task.isin(s.task)]
    t = t[t.sid % a.nparts == a.part]
    if a.limit:
        t = t.sample(min(a.limit, len(t)), random_state=0)
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    G["ref"] = dict(zip(stars.sid, stars.ref))
    G["rows"] = load_rows(t.sid.unique(), a.rows_tag, a.plate_tag)
    nt = sum(1 for v in G["tracks"].values() if v["deltas"])
    print(f"part {a.part}: {len(t):,} tasks, {len(G['rows']):,} stars, {nt} binaries with tracks", flush=True)
    tasks = t.to_dict("records")
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork"))
        it = ex.map(job, tasks, chunksize=16)
    else:
        ex, it = None, map(job, tasks)
    recs = [r for r in it if r is not None]
    if ex is not None:
        ex.shutdown()
    pd.DataFrame(recs).to_parquet(fo, index=False)
    print(f"-> {fo}", flush=True)


if __name__ == "__main__":
    main()
