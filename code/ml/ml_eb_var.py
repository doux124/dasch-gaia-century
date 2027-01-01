import argparse
import hashlib
import multiprocessing
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc
from ml_eb import CLIP, G, inject, load_rows, scan, star_arrays
from ml_eb_masknull import KEYS, mask_rows, tracks_table

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

SETS = ("test", "target", "target_null_r", "test_null_r")
NULLS = ("target_null_r", "test_null_r")
MIN_SER, A_BP, B_B = 10, 5.0, 20.0


def jitter(e, sig):
    def mad(s):
        x = e / np.sqrt(sig ** 2 + s ** 2)
        return 1.4826 * np.median(np.abs(x - np.median(x)))
    if len(e) < 10 or mad(0.0) <= 1.0:
        return 0.0
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if mad(mid) <= 1.0 else (mid, hi)
    return hi


def with_jitter(S):
    det = S["det"]
    sig = np.maximum((S["q84"] - S["q16"]) / 2, 0.02)
    e = np.clip(S["mag"] - S["ref"] - S["q50"], *CLIP)
    s = jitter(e[det], sig[det])
    st = np.sqrt(sig ** 2 + s ** 2)
    T = dict(S)
    T["q16"], T["q84"] = S["q50"] - st, S["q50"] + st
    return T, s


def series_median_shift(ser, det, x):
    out, ok = np.zeros(len(ser)), np.zeros(len(ser), bool)
    for s_ in np.unique(ser[det]):
        m = det & (ser == s_)
        if m.sum() >= MIN_SER:
            out[ser == s_] = np.median(x[m])
            ok[ser == s_] = True
    return out, ok


def series_terms(S):
    ref, ser, det = S["ref"], S["ser"], S["det"]
    cov = S["lim"] >= ref + mc.COVER
    faint = cov & (~det | (S["mag"] > ref + mc.FADE))
    e = np.clip(S["mag"] - ref - S["q50"], *CLIP)
    P = dict(S)
    P["q50"] = S["q50"] + series_median_shift(ser, det, e)[0]
    F, Pp = faint[cov].sum(), S["p"][cov].sum()
    g = (F + 1) / (Pp + 1)
    fac = np.ones(len(ser))
    for s_ in np.unique(ser[cov]):
        m = cov & (ser == s_)
        fac[ser == s_] = ((faint[m].sum() + A_BP * g) / (S["p"][m].sum() + A_BP)) / g
    P["p"] = np.clip(S["p"] * fac, 1e-4, 0.9999)
    N = cov.sum()
    f = (F + 1) / (N + 2)
    rate = np.full(len(ser), f)
    for s_ in np.unique(ser[cov]):
        m = cov & (ser == s_)
        rate[ser == s_] = (faint[m].sum() + B_B * f) / (m.sum() + B_B)
    Fb = dict(S)
    Fb["p"] = np.clip(rate, 1e-4, 0.9999)
    r = np.clip(S["mag"] - ref, *CLIP)
    sh, ok = series_median_shift(ser, det, r)
    sh = np.where(ok, sh - np.median(r[det]), 0.0) if det.any() else sh
    Fm = dict(S)
    Fm["mag"] = np.where(det, S["mag"] - sh, S["mag"])
    return P, Fb, Fm


def keep(out, k, name):
    return {f"z_{name}": out[f"z_{k}"], f"d_{name}": out[f"d_{k}"], f"ns_{name}": out[f"ns_{k}"]}


def job(task):
    g = G["rows"].get(int(task["sid"]))
    if g is None:
        return None
    S = star_arrays(g, G["ref"][int(task["sid"])])
    if len(S["t"]) < 60:
        return None
    T0, P0, phi_e, dur = task["T0"], task["P0"], task["phi_e"], task["dur"]
    rec = {"task": int(task["task"]), "n_masked": 0}
    if task["set"] in NULLS:
        tr = G["tracks"].get(task["src"])
        if tr is not None:
            m = mask_rows(S["t"], tr)
            S = {k: (S[k][~m] if k in KEYS else S[k]) for k in S}
            rec["n_masked"] = int(m.sum())
        if len(S["t"]) < 60:
            rec["error"] = "too few rows after mask"
            return rec
    if task["depth"] > 0:
        D = T0 - S["t"].min()
        S = inject(S, 1.0 / P0 + task["dtrue"] / D, T0, phi_e, dur, task["depth"], task["shape"])
        rec["n_in_true"], rec["n_det_in_true"] = S["n_in_true"], S["n_det_in_true"]
    sp = task.get("span", np.nan)
    sp = 0.5 if (sp is None or not np.isfinite(sp)) else float(sp)
    try:
        o, _, _ = scan(S, T0, P0, phi_e, dur, sp)
        rec.update({k: o[k] for k in ("n_cov", "n_det", "kappa", "mad_s")})
        for k in ("b", "m", "bp", "mp"):
            rec.update(keep(o, k, k))
        SJ, s_j = with_jitter(S)
        rec["s_jit"] = s_j
        rec.update(keep(scan(SJ, T0, P0, phi_e, dur, sp)[0], "mp", "mpJ"))
        P, Fb, Fm = series_terms(S)
        oP = scan(P, T0, P0, phi_e, dur, sp)[0]
        rec.update(keep(oP, "bp", "bpS"))
        rec.update(keep(oP, "mp", "mpS"))
        PJ, s_js = with_jitter(P)
        rec["s_jitS"] = s_js
        rec.update(keep(scan(PJ, T0, P0, phi_e, dur, sp)[0], "mp", "mpJS"))
        rec.update(keep(scan(Fb, T0, P0, phi_e, dur, sp)[0], "bp", "bS"))
        rec.update(keep(scan(Fm, T0, P0, phi_e, dur, sp)[0], "m", "mS"))
    except Exception as ex:
        rec["error"] = str(ex)[:100]
        return rec
    rec["error"] = ""
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v2")
    ap.add_argument("--vtag", required=True)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    vo = od / f"var_{a.vtag}"
    vo.mkdir(exist_ok=True)
    fo = vo / f"part_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))])
    s = s[s.error.fillna("") == ""]
    G["tracks"] = tracks_table(t, s)
    t = t[t.set.isin(SETS) & t.task.isin(s.task)]
    t = t[t.sid % a.nparts == a.part]
    if a.limit:
        t = t.sample(min(a.limit, len(t)), random_state=SEED)
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    G["ref"] = dict(zip(stars.sid, stars.ref))
    G["rows"] = load_rows(t.sid.unique(), a.rows_tag, a.plate_tag)
    print(f"part {a.part}: {len(t):,} tasks, {len(G['rows']):,} stars", flush=True)
    tasks = t.to_dict("records")
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork"))
        it = ex.map(job, tasks, chunksize=16)
    else:
        ex, it = None, map(job, tasks)
    recs = []
    for i, r in enumerate(it):
        if r is not None:
            recs.append(r)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,}", flush=True)
    if ex is not None:
        ex.shutdown()
    pd.DataFrame(recs).to_parquet(fo, index=False)
    print(f"-> {fo}", flush=True)


if __name__ == "__main__":
    main()
