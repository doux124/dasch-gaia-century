import argparse
import hashlib
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_common as mc

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

SPAN, MAX_TRIALS, MIN_IN = 0.5, 1500, 5
CLIP = (-1.0, 1.5)
NPROF, NFOLD, FOLD_W = 256, 24, 3.0
DEPTHS_TEST = (0.3, 0.5, 0.75, 1.0)
DEPTHS_TRAIN = (0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
SCORES = ("b", "m", "bp", "mp")
G = {}


def ephem_table():
    g = pd.read_parquet(mc.GAIA / "tier_a1_2026-12-02.parquet")
    g["id"] = "gdr4_" + g.SOURCE_ID.astype(str)
    g = g.rename(columns={"reference_time": "T0", "derived_primary_ecl_phase": "phi_e",
                          "derived_primary_ecl_duration": "dur", "derived_primary_ecl_depth": "depth_gaia"})
    g["P0"] = 1.0 / g.frequency
    return g[g.dur.notna() & (g.dur > 0) & g.phi_e.notna()]


def run_plan(a, od):
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    sid_of = dict(zip(stars.id, stars.sid))
    eph = ephem_table()
    s = pd.read_parquet(mc.DATA / "clean" / "summary_v1_2026-12-04.parquet")
    ua = s[(s.n_det_good >= 50) & (s.n_decades5 >= 4) & (s.error.fillna("") == "")].id
    eph = eph[eph.id.isin(ua)].reset_index(drop=True)
    sm = pd.read_parquet(mc.DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    use = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    test_names = [nm for nm in use["id"] if not mc.is_train(nm)]
    train_names = [nm for nm in use["id"] if mc.is_train(nm)]
    E = ["id", "T0", "P0", "phi_e", "dur"]
    rows = []
    for rep in range(a.reps):
        rng = np.random.default_rng(SEED if rep == 0 else SEED + 1000 + rep)
        pick = eph.iloc[rng.integers(0, len(eph), len(test_names))][E].to_dict("records")
        for i, (nm, e) in enumerate(zip(test_names, pick)):
            seed = SEED + 3000 + i if rep == 0 else SEED + 10_000_000 * rep + i
            r2 = np.random.default_rng(seed)
            base = {"set": "test", "rep": rep, "id": nm, "sid": sid_of.get(nm, -1), "src": e["id"],
                    **{k: e[k] for k in E[1:]}}
            rows.append({**base, "depth": 0.0, "shape": "none", "dtrue": np.nan})
            for depth in DEPTHS_TEST:
                dt = r2.uniform(-0.45, 0.45)
                for shape in ("box", "cos"):
                    rows.append({**base, "depth": depth, "shape": shape, "dtrue": dt})
    for rep in range(a.reps):
        rng = np.random.default_rng(SEED + 2000 + rep)
        pick = eph.iloc[rng.integers(0, len(eph), len(train_names))][E].to_dict("records")
        for i, (nm, e) in enumerate(zip(train_names, pick)):
            base = {"set": "train", "rep": rep, "id": nm, "sid": sid_of.get(nm, -1), "src": e["id"],
                    **{k: e[k] for k in E[1:]}}
            rows.append({**base, "depth": 0.0, "shape": "none", "dtrue": np.nan})
            for depth in DEPTHS_TRAIN:
                rows.append({**base, "depth": depth, "shape": "box" if rng.random() < 0.5 else "cos",
                             "dtrue": rng.uniform(-0.45, 0.45)})
    for _, e in eph.iterrows():
        rows.append({"set": "target", "rep": 0, "id": e["id"], "sid": sid_of.get(e["id"], -1), "src": e["id"],
                     **{k: e[k] for k in E[1:]}, "depth": 0.0, "shape": "none", "dtrue": np.nan})
        if e["dur"] < 0.2:
            for rep, sh in ((1, 0.25), (2, 0.75)):
                rows.append({"set": "target_null", "rep": rep, "id": e["id"], "sid": sid_of.get(e["id"], -1),
                             "src": e["id"], "T0": e["T0"], "P0": e["P0"], "phi_e": (e["phi_e"] + sh) % 1.0,
                             "dur": e["dur"], "depth": 0.0, "shape": "none", "dtrue": np.nan})
    for _, e in eph.iterrows():
        sp = 0.25 - 2 * e["dur"]
        if sp < 0.05:
            continue
        for rep, sh in ((1, 0.25), (2, 0.75)):
            rows.append({"set": "target_null_r", "rep": rep, "id": e["id"], "sid": sid_of.get(e["id"], -1),
                         "src": e["id"], "T0": e["T0"], "P0": e["P0"], "phi_e": (e["phi_e"] + sh) % 1.0,
                         "dur": e["dur"], "depth": 0.0, "shape": "none", "dtrue": np.nan, "span": sp})
    for rep in range(min(a.reps, 4)):
        rng = np.random.default_rng(SEED + 90_000 + rep)
        pick = eph.iloc[rng.integers(0, len(eph), len(test_names))][E].to_dict("records")
        for nm, e in zip(test_names, pick):
            sp = 0.25 - 2 * e["dur"]
            if sp < 0.05:
                continue
            rows.append({"set": "test_null_r", "rep": rep, "id": nm, "sid": sid_of.get(nm, -1), "src": e["id"],
                         **{k: e[k] for k in E[1:]}, "depth": 0.0, "shape": "none", "dtrue": np.nan, "span": sp})
    t = pd.DataFrame(rows)
    if "span" not in t:
        t["span"] = np.nan
    t = t[t.sid >= 0].reset_index(drop=True)
    t["task"] = np.arange(len(t))
    t.to_parquet(od / "tasks.parquet", index=False)
    print(t.groupby(["set", "shape"]).size())


def load_rows(sids, rows_tag, plate_tag):
    rd, pdir = mc.ML / f"rows_{rows_tag}", mc.ML / f"plate_{plate_tag}"
    want = set(int(x) for x in sids)
    out = {}
    for fp in sorted(rd.glob("rows_[0-9]*.parquet")):
        sid = pd.read_parquet(fp, columns=["sid"]).sid.values
        m = np.isin(sid, list(want))
        if not m.any():
            continue
        r = pd.read_parquet(fp)[m].reset_index(drop=True)
        p = pd.read_parquet(pdir / fp.name.replace("rows_", "pred_"))[m].reset_index(drop=True)
        r = pd.concat([r, p], axis=1)
        for s_, g in r.groupby("sid"):
            out[int(s_)] = g.sort_values("jd").reset_index(drop=True)
    return out


def star_arrays(g, ref):
    return {"t": g.jd.values - mc.JD_GAIA, "lim": g.lim.values.astype(float), "det": g.det.values.copy(),
            "mag": g.mag.values.astype(float), "ser": g.series.astype(str).values,
            "p": np.clip(g.p_faint.values.astype(float), 1e-4, 0.9999), "q16": g.q16.values.astype(float),
            "q50": g.q50.values.astype(float), "q84": g.q84.values.astype(float), "ref": ref}


def inject(S, fq, T0, phi_e, dur, depth, shape):
    x = (S["t"] - T0) * fq - phi_e
    u = np.abs(x - np.rint(x)) / (dur / 2)
    prof = (u < 1).astype(float) if shape == "box" else np.where(u < 1, np.cos(np.pi / 2 * u) ** 2, 0.0)
    dm = depth * prof
    m = S["det"] & (dm > 0)
    newmag = S["mag"] + np.where(m, dm, 0.0)
    gone = m & ~(newmag <= S["lim"])
    T = dict(S)
    T["mag"] = np.where(gone, np.nan, newmag)
    T["det"] = S["det"] & ~gone
    T["n_in_true"] = int((u < 1).sum())
    T["n_det_in_true"] = int(((u < 1) & T["det"]).sum())
    return T


def derive(S):
    ref = S["ref"]
    cov = S["lim"] >= ref + mc.COVER
    faint = cov & (~S["det"] | (S["mag"] > ref + mc.FADE))
    det = S["det"]
    r = np.clip(S["mag"] - ref, *CLIP)
    sig = np.maximum((S["q84"] - S["q16"]) / 2, 0.02)
    e = np.clip(S["mag"] - ref - S["q50"], *CLIP)
    return cov, faint, det, r, sig, e


def grid(t, T0, P0, dur, span=SPAN):
    D = T0 - t.min()
    n = int(min(MAX_TRIALS, 2 * span / (dur / 4) + 1))
    delta = np.linspace(-span, span, n)
    return delta, 1.0 / P0 + delta / D


def in_ecl(t, fq, T0, phi_e, dur):
    x = np.outer(fq, t - T0) - phi_e
    return np.abs(x - np.rint(x)) < dur / 2


def series_check(mask_rows, ser, faint, r, det, off, kind):
    if kind == "b":
        d = pd.DataFrame({"s": ser[mask_rows], "f": faint[mask_rows]}).groupby("s")["f"].agg(["size", "mean"])
        return int(((d["size"] >= 2) & (d["mean"] >= 0.5)).sum())
    if not (np.isfinite(off) and off > 0):
        return 0
    m = mask_rows & det
    d = pd.DataFrame({"s": ser[m], "r": r[m]}).groupby("s")["r"].agg(["size", "mean"])
    return int(((d["size"] >= 2) & (d["mean"] >= 0.5 * off)).sum())


def scan(S, T0, P0, phi_e, dur, span=SPAN):
    t = S["t"]
    cov, faint, det, r, sig, e = derive(S)
    delta, fq = grid(t, T0, P0, dur, span)
    nt = len(fq)
    tc, fc, pc = t[cov], faint[cov].astype(float), S["p"][cov]
    td, rd = t[det], r[det]
    w = 1.0 / sig[det] ** 2
    ed = e[det]
    u = ed * np.sqrt(w)
    kappa = 1.4826 * np.median(np.abs(u - np.median(u))) if len(u) else np.nan
    av = 1.0 / sig[det]
    vv = np.clip(u / kappa, -4.0, 6.0) if kappa > 0 else np.zeros_like(u)
    Nc, Fc, Pc, Nd, Sd = len(tc), fc.sum(), pc.sum(), len(td), rd.sum()
    W, WE = w.sum(), (w * ed).sum()
    A, AV, A2 = av.sum(), (av * vv).sum(), (av ** 2).sum()
    s_mad = 1.4826 * np.median(np.abs(rd - np.median(rd))) if Nd else np.nan
    Z = {k: np.full(nt, -np.inf) for k in SCORES}
    NN = {k: np.zeros(nt, int) for k in SCORES}
    OFF = {"m": np.full(nt, np.nan), "mp": np.full(nt, np.nan)}
    for a0 in range(0, nt, 250):
        sl = slice(a0, a0 + 250)
        if Nc:
            M = in_ecl(tc, fq[sl], T0, phi_e, dur)
            n = M.sum(1)
            k = M @ fc
            sp = M @ pc
            bad = (n < MIN_IN) | (Nc - n < 50)
            with np.errstate(divide="ignore", invalid="ignore"):
                p0 = (Fc - k + 1) / (Nc - n + 2)
                z = (k - n * p0) / np.sqrt(n * p0 * (1 - p0))
                s = (Fc - k + 1) / (Pc - sp + 1)
                Q = np.clip(s[:, None] * pc[None, :], 1e-4, 0.999)
                mu = (M * Q).sum(1)
                var = np.maximum((M * (Q * (1 - Q))).sum(1), 1e-3)
                zp = (k - mu) / np.sqrt(var)
            z[bad], zp[bad] = -np.inf, -np.inf
            Z["b"][sl], Z["bp"][sl], NN["b"][sl], NN["bp"][sl] = z, zp, n, n
        if Nd and s_mad > 0:
            M = in_ecl(td, fq[sl], T0, phi_e, dur)
            n = M.sum(1)
            si = M @ rd
            Win, Ein = M @ w, M @ (w * ed)
            Ain, AVin, A2in = M @ av, M @ (av * vv), M @ (av ** 2)
            bad = (n < MIN_IN) | (Nd - n < 50)
            with np.errstate(divide="ignore", invalid="ignore"):
                o = si / n - (Sd - si) / (Nd - n)
                z = o / (s_mad * np.sqrt(1 / n + 1 / (Nd - n)))
                Wout = W - Win
                mo = (WE - Ein) / Wout
                op = Ein / Win - mo
                Aout = A - Ain
                vo = (AV - AVin) / Aout
                zp = (AVin - vo * Ain) / np.sqrt(A2in + Ain ** 2 * (A2 - A2in) / Aout ** 2)
            z[bad], zp[bad] = -np.inf, -np.inf
            Z["m"][sl], Z["mp"][sl], NN["m"][sl], NN["mp"][sl] = z, zp, n, n
            OFF["m"][sl], OFF["mp"][sl] = o, op
    out = {"n_trials": nt, "n_rows": len(t), "n_cov": Nc, "n_det": Nd, "faint_rate": Fc / max(Nc, 1),
           "mean_p": Pc / max(Nc, 1), "mad_s": float(s_mad), "kappa": float(kappa),
           "D_days": float(T0 - t.min())}
    width = max(1, int(round(dur / (delta[1] - delta[0])))) if nt > 1 else 1
    for k in SCORES:
        z = Z[k]
        i = int(np.argmax(z))
        out[f"z_{k}"], out[f"d_{k}"], out[f"n_{k}"] = float(z[i]), float(delta[i]), int(NN[k][i])
        far = np.abs(np.arange(nt) - i) > width
        out[f"z2_{k}"] = float(z[far].max()) if far.any() else -np.inf
        mrow = in_ecl(t, fq[i:i + 1], T0, phi_e, dur)[0]
        if k in ("b", "bp"):
            out[f"ns_{k}"] = series_check(mrow & cov, S["ser"], faint, r, det, np.nan, "b")
            out[f"k_{k}"] = int((mrow & cov & faint).sum())
        else:
            off = OFF[k][i]
            rr = r if k == "m" else e
            out[f"ns_{k}"] = series_check(mrow, S["ser"], faint, rr, det, off, "m")
            out[f"off_{k}"] = float(off)
    xg = np.linspace(-SPAN, SPAN, NPROF)
    prof = np.stack([np.interp(xg, delta, np.where(np.isfinite(Z[k]), Z[k], 0.0)) for k in SCORES])
    ib = int(np.argmax(np.maximum(Z["bp"], Z["mp"])))
    x = (t - T0) * fq[ib] - phi_e
    uu = (x - np.rint(x)) / dur
    edges = np.linspace(-FOLD_W, FOLD_W, NFOLD + 1)
    bi = np.digitize(uu, edges) - 1
    ok = (bi >= 0) & (bi < NFOLD)
    fold = np.zeros((4, NFOLD))
    s_all = (Fc + 1) / (Pc + 1)
    for j in range(NFOLD):
        mj = ok & (bi == j)
        mc_, md_ = mj & cov, mj & det
        if mc_.any():
            pj = S["p"][mc_]
            fold[0, j] = mc_.sum()
            qj = np.clip(s_all * pj, 1e-4, 0.999)
            fold[1, j] = (faint[mc_].sum() - qj.sum()) / np.sqrt(max((qj * (1 - qj)).sum(), 1e-3))
        if md_.any():
            fold[2, j] = md_.sum()
            aj = 1 / sig[md_]
            vj = np.clip(e[md_] * aj / kappa, -4.0, 6.0) if kappa > 0 else np.zeros(md_.sum())
            fold[3, j] = (aj * vj).sum() / np.sqrt((aj ** 2).sum())
    out["d_best_p"] = float(delta[ib])
    return out, prof.astype(np.float16), fold.astype(np.float16)


def task_job(task):
    g = G["rows"].get(int(task["sid"]))
    if g is None:
        return None
    ref = G["ref"][int(task["sid"])]
    S = star_arrays(g, ref)
    T0, P0, phi_e, dur = task["T0"], task["P0"], task["phi_e"], task["dur"]
    if len(S["t"]) < 60:
        return None
    extra = {}
    if task["depth"] > 0:
        D = T0 - S["t"].min()
        fq = 1.0 / P0 + task["dtrue"] / D
        S = inject(S, fq, T0, phi_e, dur, task["depth"], task["shape"])
        extra = {"n_in_true": S["n_in_true"], "n_det_in_true": S["n_det_in_true"]}
    sp = task.get("span", np.nan)
    sp = SPAN if (sp is None or not np.isfinite(sp)) else float(sp)
    try:
        out, prof, fold = scan(S, T0, P0, phi_e, dur, sp)
    except Exception as ex:
        return {"task": int(task["task"]), "error": str(ex)[:100]}, None, None
    return {"task": int(task["task"]), "error": "", **extra, **out}, prof, fold


def run_scan(a, od):
    t = pd.read_parquet(od / "tasks.parquet")
    t = t[t.sid % a.nparts == a.part]
    if a.sets:
        t = t[t.set.isin(a.sets.split(","))]
    fo = od / f"scan_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    ref = dict(zip(stars.sid, stars.ref))
    rows = load_rows(t.sid.unique(), a.rows_tag, a.plate_tag)
    print(f"part {a.part}: {len(t):,} tasks, {len(rows):,} stars loaded", flush=True)
    recs, profs, folds, ids = [], [], [], []
    tasks = t.to_dict("records")
    G["rows"], G["ref"] = rows, ref
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork"))
        it = ex.map(task_job, tasks, chunksize=16)
    else:
        ex, it = None, map(task_job, tasks)
    if True:
        for i, res in enumerate(it):
            if res is None:
                continue
            rec, prof, fold = res
            recs.append(rec)
            if prof is not None:
                profs.append(prof)
                folds.append(fold)
                ids.append(rec["task"])
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1:,} done", flush=True)
    if ex is not None:
        ex.shutdown()
    pd.DataFrame(recs).to_parquet(fo, index=False)
    np.savez_compressed(od / f"prof_{a.part:03d}.npz", task=np.array(ids), prof=np.stack(profs), fold=np.stack(folds))
    print(f"-> {fo}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "scan"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v1")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=8)
    ap.add_argument("--sets", default="")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    {"plan": run_plan, "scan": run_scan}[a.mode](a, od)


if __name__ == "__main__":
    main()
