import argparse
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "search"))
from injection import load_control
from mira_lib import JD_1900, measure, measure_v2

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
SIGMAS = (0.0, 0.01, 0.02, 0.04, 0.06)
RATES = (0.0, 1e-3, -1e-3)
AMP = 3.0


def cycles(t0, t1, P0, rate, sigma, rng):
    starts, lens = [], []
    t = t0 - rng.uniform(0, P0)
    end = max(t1, JD_1900 + 120.5 * 365.25)
    while t < end:
        y = 1900.0 + (t - JD_1900) / 365.25
        L = P0 * (1 + rate * (y - 1940.0)) * (1 + sigma * rng.standard_normal())
        L = max(L, 0.3 * P0)
        starts.append(t)
        lens.append(L)
        t += L
    return np.array(starts), np.array(lens)


def job(args):
    name, seed, n_boot, spread = args
    rng = np.random.default_rng(seed)
    c, ref = load_control(name)
    out = []
    for sigma in SIGMAS:
        for rate in RATES:
            P0 = float(rng.uniform(150.0, 600.0))
            st, ln = cycles(c.jd.min(), c.jd.max(), P0, rate, sigma, rng)
            jd = c.jd.values
            i = np.clip(np.searchsorted(st, jd, "right") - 1, 0, len(st) - 1)
            phase = (jd - st[i]) / ln[i]
            sig = AMP / 2 * (1 - np.cos(2 * np.pi * phase))
            m = c.det.values
            newmag = c.mag.values + np.where(m, sig, 0.0)
            keep = c.use.values & m & (newmag <= c.lim.values)
            ys = 1900.0 + (st - JD_1900) / 365.25
            g = (ys >= 2014.5) & (ys < 2020.0)
            p_gaia = float(ln[g].mean()) if g.any() else P0 * (1 + rate * 77)
            if keep.sum() < 60:
                out.append((name, sigma, rate, P0, p_gaia, int(keep.sum())) + (np.nan,) * 12 + ({},))
                continue
            r = measure(jd[keep], newmag[keep], c.err.values[keep].astype(float), p_gaia)
            out.append((name, sigma, rate, P0, p_gaia, int(keep.sum()), r["rate"], r["rate_se"], r["rate_over"],
                        r["n_indep"], r["n_over"], r["gaia_rate"], r["gaia_pred_resid"],
                        float(abs(r["p_century"] / (P0 * (1 + rate * 0)) - 1)), r["rate_gd"], r["y_dasch"],
                        r["p_early"], r["p_late"],
                        measure_v2(jd[keep], newmag[keep], c.err.values[keep].astype(float), p_gaia, seed,
                                   n_boot, spread)))
    return out


COLS = ["id", "sigma", "rate_inj", "P0", "p_gaia", "n_det", "rate", "rate_se", "rate_over", "n_indep", "n_over",
        "gaia_rate", "gaia_pred_resid", "century_err", "rate_gd", "y_dasch", "p_early", "p_late", "v2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--robust", action="store_true", help="era spread = 1.4826 x MAD of 200 bootstrap periods")
    ap.add_argument("--spread-all", action="store_true",
                    help="200 resamples; save the SD, MAD and central-90% spreads of each era (boot_<era> = SD)")
    a = ap.parse_args()
    n_boot, spread = (200, "all") if a.spread_all else (200, "mad") if a.robust else (20, "sd")
    od = DATA / "clean" / f"mira_jitter_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    use = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    jobs = [(nm, SEED + 5000 + i, n_boot, spread) for i, nm in enumerate(use["id"].head(a.n))]
    od.mkdir(parents=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs, chunksize=4):
            rows.extend(r)
    df = pd.DataFrame(rows, columns=COLS)
    df = pd.concat([df.drop(columns="v2"), pd.DataFrame(list(df["v2"]))], axis=1)
    df.to_parquet(od / "runs.parquet", index=False)
    rep = {}
    print("rate = dlnP/dt per yr from independent 20-yr blocks (>= 3 blocks)")
    for sigma in SIGMAS:
        d = df[(df.sigma == sigma) & df.rate.notna()]
        null = d[d.rate_inj == 0]
        q95, q99 = float(null.rate.abs().quantile(0.95)), float(null.rate.abs().quantile(0.99))
        qg = float(null.gaia_rate.abs().quantile(0.99))
        det = d[d.rate_inj != 0]
        hit = float(((det.rate.abs() > q99) & (np.sign(det.rate) == np.sign(det.rate_inj))).mean())
        both = float(((det.rate.abs() > q99) & (np.sign(det.rate) == np.sign(det.rate_inj))
                      & (np.sign(det.gaia_rate) == np.sign(det.rate_inj))).mean())
        rep[str(sigma)] = {"n_null": len(null), "null_abs_rate_95": q95, "null_abs_rate_99": q99,
                           "null_rate_robust_sd": float(1.4826 * (null.rate - null.rate.median()).abs().median()),
                           "null_abs_gaia_rate_99": qg, "detect_1e-3_far1pct": hit,
                           "detect_1e-3_far1pct_gaia_agrees": both,
                           "rate_ratio_median": float((det.rate / det.rate_inj).median()),
                           "frac_with_3_blocks": float(df[df.sigma == sigma].rate.notna().mean())}
        print(f"sigma {sigma:.2f}: null |rate| 95% {q95:.2e}, 99% {q99:.2e}, robust sd {rep[str(sigma)]['null_rate_robust_sd']:.2e}; "
              f"+-1e-3 found {hit:.0%} (with Gaia agreeing {both:.0%}); est/true {rep[str(sigma)]['rate_ratio_median']:.2f}")
    print("rate_gd = ln(P_gaia / P_dasch) / (2017 - median DASCH year), all stars with >= 60 detections")
    for sigma in SIGMAS:
        d = df[(df.sigma == sigma) & df.rate_gd.notna()]
        null = d[d.rate_inj == 0]
        q95, q99 = float(null.rate_gd.abs().quantile(0.95)), float(null.rate_gd.abs().quantile(0.99))
        det = d[d.rate_inj != 0]
        hit = float(((det.rate_gd.abs() > q99) & (np.sign(det.rate_gd) == np.sign(det.rate_inj))).mean())
        rsd = float(1.4826 * (null.rate_gd - null.rate_gd.median()).abs().median())
        rep[str(sigma)].update({"n_null_gd": len(null), "null_abs_rate_gd_95": q95, "null_abs_rate_gd_99": q99,
                                "null_rate_gd_robust_sd": rsd, "detect_1e-3_gd_far1pct": hit,
                                "rate_gd_ratio_median": float((det.rate_gd / det.rate_inj).median())})
        print(f"sigma {sigma:.2f}: null |rate_gd| 95% {q95:.2e}, 99% {q99:.2e}, robust sd {rsd:.2e}; "
              f"+-1e-3 found {hit:.0%}; est/true {rep[str(sigma)]['rate_gd_ratio_median']:.2f}")
    with open(od / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
