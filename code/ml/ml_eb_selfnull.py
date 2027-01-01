import argparse
import hashlib
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_common as mc
from ml_eb import MIN_IN, G, derive, inject, load_rows, star_arrays

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

K = 128
SETS = ("test", "target", "target_null_r", "test_null_r")
QS = (0.05, 0.16, 0.5, 0.84, 0.95)


def window_z(S, fq, T0, phis, dur):
    t = S["t"]
    cov, faint, det, r, sig, e = derive(S)
    tc, fc, pc = t[cov], faint[cov].astype(float), S["p"][cov]
    td, rd = t[det], r[det]
    w = 1.0 / sig[det] ** 2
    ed = e[det]
    u = ed * np.sqrt(w)
    kappa = 1.4826 * np.median(np.abs(u - np.median(u))) if len(u) else np.nan
    av = 1.0 / sig[det]
    vv = np.clip(u / kappa, -4.0, 6.0) if kappa > 0 else np.zeros_like(u)
    Nc, Fc, Pc, Nd, Sd = len(tc), fc.sum(), pc.sum(), len(td), rd.sum()
    A, AV, A2 = av.sum(), (av * vv).sum(), (av ** 2).sum()
    s_mad = 1.4826 * np.median(np.abs(rd - np.median(rd))) if Nd else np.nan
    out = {k: np.full(len(phis), np.nan) for k in ("b", "bp", "m", "mp")}

    def member(tt, f):
        x = f * (tt - T0)
        X = x[None, :] - phis[:, None]
        return (np.abs(X - np.rint(X)) < dur / 2).astype(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        for k in ("b", "bp"):
            if not Nc:
                continue
            M = member(tc, fq[k])
            n = M.sum(1)
            kk = M @ fc
            bad = (n < MIN_IN) | (Nc - n < 50)
            if k == "b":
                p0 = (Fc - kk + 1) / (Nc - n + 2)
                z = (kk - n * p0) / np.sqrt(n * p0 * (1 - p0))
            else:
                sp = M @ pc
                s = (Fc - kk + 1) / (Pc - sp + 1)
                Q = np.clip(s[:, None] * pc[None, :], 1e-4, 0.999)
                mu = (M * Q).sum(1)
                var = np.maximum((M * (Q * (1 - Q))).sum(1), 1e-3)
                z = (kk - mu) / np.sqrt(var)
            z[bad] = np.nan
            out[k] = z
        for k in ("m", "mp"):
            if not (Nd and s_mad > 0):
                continue
            M = member(td, fq[k])
            n = M.sum(1)
            bad = (n < MIN_IN) | (Nd - n < 50)
            if k == "m":
                si = M @ rd
                o = si / n - (Sd - si) / (Nd - n)
                z = o / (s_mad * np.sqrt(1 / n + 1 / (Nd - n)))
            else:
                Ain, AVin, A2in = M @ av, M @ (av * vv), M @ (av ** 2)
                Aout = A - Ain
                vo = (AV - AVin) / Aout
                z = (AVin - vo * Ain) / np.sqrt(A2in + Ain ** 2 * (A2 - A2in) / Aout ** 2)
            z[bad] = np.nan
            out[k] = z
    return out


def job(task):
    g = G["rows"].get(int(task["sid"]))
    if g is None:
        return None
    S = star_arrays(g, G["ref"][int(task["sid"])])
    if len(S["t"]) < 60:
        return None
    T0, P0, phi_e, dur = task["T0"], task["P0"], task["phi_e"], task["dur"]
    D = T0 - S["t"].min()
    if task["depth"] > 0:
        S = inject(S, 1.0 / P0 + task["dtrue"] / D, T0, phi_e, dur, task["depth"], task["shape"])
    rec = {"task": int(task["task"])}
    phis = phi_e + np.arange(K) / K
    fq = {k: 1.0 / P0 + (task[f"d_{k}"] if np.isfinite(task[f"d_{k}"]) else 0.0) / D for k in ("b", "bp", "m", "mp")}
    try:
        Z = window_z(S, fq, T0, phis, dur)
    except Exception as ex:
        rec["error"] = str(ex)[:100]
        return rec
    rec["error"] = ""
    for k, z in Z.items():
        rec[f"w0_{k}"] = float(z[0])
        zz = z[np.isfinite(z)]
        rec[f"nw_{k}"] = int(len(zz))
        if len(zz) >= 16:
            q = np.quantile(zz, QS)
            for qq, v in zip(QS, q):
                rec[f"q{int(round(100 * qq)):02d}_{k}"] = float(v)
            rec[f"mad_{k}"] = float(1.4826 * np.median(np.abs(zz - np.median(zz))))
            rec[f"rms_{k}"] = float(np.sqrt(np.mean(zz ** 2)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v2")
    ap.add_argument("--stag", required=True)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    so = od / f"selfnull_{a.stag}"
    so.mkdir(exist_ok=True)
    fo = so / f"part_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    t = pd.read_parquet(od / "tasks.parquet")
    t = t[t.set.isin(SETS)]
    t = t[t.sid % a.nparts == a.part]
    s = pd.concat([pd.read_parquet(f, columns=["task", "error", "d_b", "d_m", "d_bp", "d_mp"])
                   for f in sorted(od.glob("scan_*.parquet"))])
    s = s[s.error.fillna("") == ""].drop(columns="error")
    t = t.merge(s, on="task", how="inner")
    if a.limit:
        t = t.sample(min(a.limit, len(t)), random_state=SEED)
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    G["ref"] = dict(zip(stars.sid, stars.ref))
    G["rows"] = load_rows(t.sid.unique(), a.rows_tag, a.plate_tag)
    print(f"part {a.part}: {len(t):,} tasks, {len(G['rows']):,} stars", flush=True)
    tasks = t.to_dict("records")
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork"))
        it = ex.map(job, tasks, chunksize=32)
    else:
        ex, it = None, map(job, tasks)
    recs = []
    for i, r in enumerate(it):
        if r is not None:
            recs.append(r)
        if (i + 1) % 10000 == 0:
            print(f"  {i + 1:,}", flush=True)
    if ex is not None:
        ex.shutdown()
    pd.DataFrame(recs).to_parquet(fo, index=False)
    print(f"-> {fo}", flush=True)


if __name__ == "__main__":
    main()
