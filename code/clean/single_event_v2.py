import argparse
import hashlib
import json
import zlib
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from injection import INJ_DEPTHS, INJ_DURS, SE_CENS, SE_DURS, inject_box, load_control

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
FADE, COVER = 0.75, 0.5
MBINS = [0.5, 1.0, 1.5, 2.0, 3.0, 99.0]
PRIOR = 20.0
PT = {}
PM = None
PT3 = {}


def is_train(name):
    return zlib.crc32(name.encode()) % 2 == 0


def build_ptable(zp_dir):
    st = pd.read_parquet(zp_dir / "stars.parquet")
    st = st[st["id"].map(is_train)]
    r = pd.read_parquet(zp_dir / "rows.parquet", columns=["sid", "series", "year", "det", "use", "lim", "resid"])
    r = r[r.sid.isin(st.sid)].merge(st[["sid", "ref"]], on="sid")
    r = r[r.use & (r.lim >= r.ref + COVER)]
    r["mb"] = pd.cut(r.lim - r.ref, MBINS, right=False, labels=False)
    r["faint"] = ~r.det | (r.resid > FADE)
    pm = r.groupby("mb")["faint"].mean()
    t = r.groupby(["series", "mb"], observed=True)["faint"].agg(["sum", "size"]).reset_index()
    t["p"] = (t["sum"] + PRIOR * t["mb"].map(pm)) / (t["size"] + PRIOR)
    r["yb"] = (np.floor(r.year / 2) * 2).astype(int)
    t3 = r.groupby(["series", "yb", "mb"], observed=True)["faint"].agg(["sum", "size"]).reset_index()
    base = t.set_index(["series", "mb"])["p"]
    t3["p"] = (t3["sum"] + PRIOR * base.reindex(list(zip(t3.series, t3.mb))).values) / (t3["size"] + PRIOR)
    return t, pm, t3


def _init(pt, pm, pt3):
    global PT, PM, PT3
    PT, PM, PT3 = pt, pm, pt3


def covered_rows(c, ref):
    m = c.use.values & (c.lim.values >= ref + COVER)
    cc = c[m]
    faint = (~cc.det.values) | (cc.mag.values > ref + FADE)
    mb = np.clip(np.searchsorted(MBINS, cc.lim.values - ref, side="right") - 1, 0, len(MBINS) - 2)
    ser = cc.series.astype(str).values
    p = np.array([PT.get((s, b), PM[b]) for s, b in zip(ser, mb)])
    yb = (np.floor(cc.year.values / 2) * 2).astype(int)
    p3 = np.array([PT3.get((s, y, b), q) for s, y, b, q in zip(ser, yb, mb, p)])
    return cc.year.values, faint, {"v1": p, "v2": p, "v3": p3}, ser


def score(y, f, p, model):
    o = np.argsort(y)
    y, f, p = y[o], f[o].astype(float), p[o]
    cf = np.concatenate([[0.0], np.cumsum(f)])
    cp = np.concatenate([[0.0], np.cumsum(p)])
    cp2 = np.concatenate([[0.0], np.cumsum(p * p)])
    n, ft, pt = len(y), cf[-1], cp[-1]
    best = (-np.inf, np.nan, np.nan, 0)
    for dur in SE_DURS:
        lo = np.searchsorted(y, SE_CENS - dur / 2, "left")
        hi = np.searchsorted(y, SE_CENS + dur / 2, "right")
        n_in = hi - lo
        k = cf[hi] - cf[lo]
        n_out = n - n_in
        with np.errstate(divide="ignore", invalid="ignore"):
            if model == "v1":
                p0 = (ft - k + 1) / (n_out + 2)
                z = (k - n_in * p0) / np.sqrt(n_in * p0 * (1 - p0))
            else:
                mu = cp[hi] - cp[lo]
                m2 = cp2[hi] - cp2[lo]
                s = (ft - k + 1) / (pt - mu + 1)
                e = np.minimum(s * mu, 0.99 * n_in)
                var = np.maximum(np.minimum(s * mu - s * s * m2, e * (1 - e / np.maximum(n_in, 1))), 1.0)
                z = (k - e) / np.sqrt(var)
        z[(n_in < 10) | (n_out < 50)] = -np.inf
        i = int(np.argmax(z))
        if z[i] > best[0]:
            best = (float(z[i]), float(SE_CENS[i]), dur, int(n_in[i]))
    return best


def n_series(y, f, ser, cen, dur):
    if not np.isfinite(cen):
        return 0
    m = np.abs(y - cen) <= dur / 2
    if not m.any():
        return 0
    d = pd.DataFrame({"s": ser[m], "f": f[m]}).groupby("s")["f"].agg(["size", "mean"])
    return int(((d["size"] >= 2) & (d["mean"] >= 0.5)).sum())


def job(args):
    name, seed = args
    rng = np.random.default_rng(seed)
    c, ref = load_control(name)
    null, inj = [], []
    y, f, p, ser = covered_rows(c, ref)
    for model in ("v1", "v2", "v3"):
        b = score(y, f, p[model], model)
        null.append((name, model, ref, len(y), *b, n_series(y, f, ser, b[1], b[2])))
    yr0, yr1 = c.year.min(), c.year.max()
    for depth in INJ_DEPTHS:
        for dur in INJ_DURS:
            cen = rng.uniform(max(1890.0, yr0), min(1985.0, yr1))
            ci = inject_box(c, np.abs(c.year.values - cen) <= dur / 2, depth)
            y, f, p, ser = covered_rows(ci, ref)
            n_inside = int((np.abs(y - cen) <= dur / 2).sum())
            for model in ("v1", "v2", "v3"):
                b = score(y, f, p[model], model)
                inj.append((name, model, ref, depth, dur, cen, n_inside, *b, n_series(y, f, ser, b[1], b[2])))
    return null, inj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--zp-tag", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    od = DATA / "clean" / f"se2_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    t, pm, t3 = build_ptable(DATA / "clean" / f"zp_{a.zp_tag}")
    od.mkdir(parents=True)
    t.to_csv(od / "ptable.csv", index=False)
    t3.to_csv(od / "ptable_v3.csv", index=False)
    pt3 = {(s, int(y), int(b)): float(p) for s, y, b, p in zip(t3.series.astype(str), t3.yb, t3.mb, t3.p)}
    pt = {(s, int(b)): float(p) for s, b, p in zip(t.series.astype(str), t.mb, t.p)}
    pmd = {int(k): float(v) for k, v in pm.items()}
    print("all-series faint rate by margin bin:", {MBINS[k]: round(v, 3) for k, v in pmd.items()}, flush=True)
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    use = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    jobs = [(nm, SEED + 1000 + i) for i, nm in enumerate(use["id"]) if not is_train(nm)]
    print(f"{len(jobs):,} held-out usable controls", flush=True)
    nulls, injs = [], []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(pt, pmd, pt3)) as ex:
        for nl, ij in ex.map(job, jobs, chunksize=8):
            nulls.extend(nl)
            injs.extend(ij)
    nd = pd.DataFrame(nulls, columns=["id", "model", "ref", "n", "z", "centre", "dur", "n_in", "n_series"])
    idf = pd.DataFrame(injs, columns=["id", "model", "ref", "depth", "dur_inj", "cen_inj", "n_inside", "z", "cen",
                                      "dur", "n_in", "n_series"])
    nd.to_parquet(od / "null.parquet", index=False)
    idf.to_parquet(od / "inj.parquet", index=False)
    rep = {"n_test": len(jobs)}
    for model in ("v1", "v2", "v3"):
        z = nd.loc[nd.model == model, "z"]
        thr = float(z.quantile(0.99))
        s = idf[idf.model == model].copy()
        s["rec"] = (np.abs(s.cen - s.cen_inj) <= (s.dur_inj + s.dur) / 2) & (s.z >= thr)
        s["nb"] = pd.cut(s.n_inside, [-1, 9, 19, 39, 79, 100000])
        hi = nd[(nd.model == model) & (nd.z >= thr)]
        tab = s[s.depth >= 1].groupby("nb", observed=True)["rec"].mean().round(3)
        grid = s.pivot_table(index="depth", columns="dur_inj", values="rec", aggfunc="mean").round(3)
        rep[model] = {"null_median": float(z.median()), "thr_far_1pct": thr, "thr_far_0.1pct": float(z.quantile(0.999)),
                      "false_alarm_decades": (hi.centre // 10 * 10).value_counts().sort_index().to_dict(),
                      "recovery_depth_ge1_by_plates_inside": {str(k): v for k, v in tab.items()},
                      "recovery_grid": {str(k): v for k, v in grid.to_dict().items()}}
        print(f"\n{model}: null median z {z.median():.2f}, FAR 1% threshold {thr:.2f}, 0.1% {z.quantile(0.999):.2f}")
        print("  false alarms at FAR 1% by decade:", rep[model]["false_alarm_decades"])
        print("  recovery of fades >= 1 mag by plates inside the event:", tab.to_dict())
        print(grid.to_string())
        z2 = nd.loc[nd.model == model, "z"].where(nd.loc[nd.model == model, "n_series"] >= 2, -np.inf)
        thr2 = float(np.quantile(z2, 0.99))
        s["rec2"] = (np.abs(s.cen - s.cen_inj) <= (s.dur_inj + s.dur) / 2) & (s.z >= thr2) & (s.n_series >= 2)
        tab2 = s[s.depth >= 1].groupby("nb", observed=True)["rec2"].mean().round(3)
        hi2 = nd[(nd.model == model) & (nd.z >= thr2) & (nd.n_series >= 2)]
        rep[model]["two_series"] = {"thr_far_1pct": thr2,
                                    "frac_null_with_2_series": float((nd.loc[nd.model == model, "n_series"] >= 2).mean()),
                                    "false_alarm_decades": (hi2.centre // 10 * 10).value_counts().sort_index().to_dict(),
                                    "recovery_depth_ge1_by_plates_inside": {str(k): v for k, v in tab2.items()},
                                    "recovery_grid": {str(k): v for k, v in s.pivot_table(index="depth", columns="dur_inj", values="rec2", aggfunc="mean").round(3).to_dict().items()}}
        print(f"  with the 2-series check: FAR 1% threshold {thr2:.2f}; recovery of fades >= 1 mag by plates inside:",
              tab2.to_dict())
    with open(od / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
