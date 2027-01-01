import argparse
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares, LombScargle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dasch_clean import clean, read_raw

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
FADE, COVER_MARGIN = 0.75, 0.5
SE_DURS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
SE_CENS = np.arange(1885.0, 1995.0, 0.25)
INJ_DEPTHS = (0.5, 0.75, 1.0, 1.5, 2.5)
INJ_DURS = (0.5, 1.0, 2.0, 4.0)
BLS_PERIODS = np.exp(np.linspace(np.log(300.0), np.log(15000.0), 60000))
BLS_DURS = [15.0, 30.0, 60.0, 90.0]
BLS_DEPTHS = (0.3, 0.5, 1.0)
MIRA_AMPS = (1.5, 3.0)
MIRA_RATES = (0.0, 1e-3, -1e-3, 3e-3, -3e-3)
JD_1900 = 2415020.5
BAD = set()


def single_event(y, f):
    o = np.argsort(y)
    y, f = y[o], f[o].astype(float)
    cf = np.concatenate([[0.0], np.cumsum(f)])
    n, ftot = len(y), cf[-1]
    best = (-np.inf, np.nan, np.nan, 0, 0)
    for dur in SE_DURS:
        lo = np.searchsorted(y, SE_CENS - dur / 2, "left")
        hi = np.searchsorted(y, SE_CENS + dur / 2, "right")
        n_in = hi - lo
        k = cf[hi] - cf[lo]
        n_out = n - n_in
        p0 = (ftot - k + 1) / (n_out + 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (k - n_in * p0) / np.sqrt(n_in * p0 * (1 - p0))
        z[(n_in < 10) | (n_out < 50)] = -np.inf
        i = int(np.argmax(z))
        if z[i] > best[0]:
            best = (float(z[i]), float(SE_CENS[i]), dur, int(n_in[i]), int(k[i]))
    return best


def faint_flags(c, ref):
    det = c.use & c.det
    ul = c.use & ~c.det & (c.lim >= ref + COVER_MARGIN)
    rows = det | ul
    faint = (det & (c.mag > ref + FADE)) | ul
    return c.year.values[rows.values], faint.values[rows.values]


def bls_best(jd, mag, err, ref):
    flux = 10 ** (-0.4 * (mag - ref))
    r = BoxLeastSquares(jd, flux, dy=flux * err * 0.921).power(BLS_PERIODS, BLS_DURS, objective="snr")
    i = int(np.argmax(r.power))
    return float(BLS_PERIODS[i]), float(r.power[i]), float(r.duration[i])


def ls_period(jd, mag, err, lo, hi):
    freq = np.linspace(1 / hi, 1 / lo, 20000)
    return float(1 / freq[np.argmax(LombScargle(jd, mag, err).power(freq))])


def mira_blocks(jd, mag, err):
    yr = 1900.0 + (jd - JD_1900) / 365.25
    pc = ls_period(jd, mag, err, 150.0, 800.0)
    out = []
    for start in range(1880, 1990, 10):
        m = (yr >= start) & (yr < start + 20)
        if m.sum() < 40:
            continue
        out.append((start + 10.0, ls_period(jd[m], mag[m], err[m], 0.75 * pc, 1.25 * pc)))
    return pc, out


def trend_slope(year, mag):
    b = np.floor(year / 5) * 5
    s = pd.DataFrame({"b": b, "m": mag}).groupby("b")["m"].agg(["median", "size"])
    s = s[s["size"] >= 5]
    if len(s) < 4 or s.index.max() - s.index.min() < 40:
        return np.nan
    return float(np.polyfit(s.index.values + 2.5, s["median"].values, 1)[0] * 100)


def _init(bad):
    global BAD
    BAD = bad


def load_control(name):
    d = read_raw(DATA / "lc" / f"{name}.csv.gz")
    c0 = clean(d, 99.0)
    good = c0[c0.use & c0.det & ~c0.near_lim]
    ref = float(good.mag.median())
    c = clean(d, ref)
    c["ekey"] = c.series.astype(str) + c.plate.astype(int).astype(str).str.zfill(5) + "_" + c.exp.fillna(0).astype(int).astype(str)
    return c.reset_index(drop=True), ref


def inject_box(c, mask, depth):
    c = c.copy()
    m = mask & c.det.values
    newmag = c.mag.values + np.where(m, depth, 0.0)
    gone = m & ~(newmag <= c.lim.values)
    c["mag"] = np.where(gone, np.nan, newmag)
    c["det"] = c.det.values & ~gone
    return c


def job(args):
    name, seed, heavy = args
    rng = np.random.default_rng(seed)
    c, ref = load_control(name)
    out = {"se_null": [], "se_inj": [], "bls_null": [], "bls_inj": [], "mira_inj": [], "trend": []}
    good = c[c.use & c.det & ~c.near_lim]
    out["trend"].append((name, ref, len(good), trend_slope(good.year.values, good.mag.values)))
    cb = c[~c.ekey.isin(BAD)]
    for label, cc in (("all", c), ("bad_dropped", cb)):
        y, f = faint_flags(cc, ref)
        z, cen, dur, n_in, k = single_event(y, f)
        out["se_null"].append((name, label, ref, len(y), int(f.sum()), z, cen, dur, n_in, k))
    yr0, yr1 = c.year.min(), c.year.max()
    for depth in INJ_DEPTHS:
        for dur in INJ_DURS:
            cen = rng.uniform(max(1890.0, yr0), min(1985.0, yr1))
            for label, cc in (("all", c), ("bad_dropped", cb)):
                ci = inject_box(cc, np.abs(cc.year.values - cen) <= dur / 2, depth)
                y, f = faint_flags(ci, ref)
                n_inside = int((np.abs(y - cen) <= dur / 2).sum())
                z, fc, fd, n_in, k = single_event(y, f)
                out["se_inj"].append((name, label, ref, depth, dur, cen, n_inside, z, fc, fd))
    if not heavy:
        return out
    det = c[c.use & c.det]
    jd, mag, err = det.jd.values, det.mag.values.astype(float), det.err.values.astype(float)
    p, snr, dd = bls_best(jd, mag, err, ref)
    out["bls_null"].append((name, ref, len(det), p, snr, dd))
    for depth in BLS_DEPTHS:
        P = float(np.exp(rng.uniform(np.log(400.0), np.log(8000.0))))
        D = float(min(rng.uniform(15.0, 90.0), P / 5))
        t0 = rng.uniform(0, P)
        ph = np.mod(c.jd.values - t0, P)
        ci = inject_box(c, ph < D, depth)
        di = ci[ci.use & ci.det]
        n_in_ecl = int((np.mod(di.jd.values - t0, P) < D).sum())
        p, snr, dd = bls_best(di.jd.values, di.mag.values.astype(float), di.err.values.astype(float), ref)
        out["bls_inj"].append((name, ref, depth, P, D, n_in_ecl, p, snr, dd))
    for amp in MIRA_AMPS:
        for rate in MIRA_RATES:
            P0 = float(rng.uniform(150.0, 600.0))
            t = c.jd.values - (JD_1900 + 40 * 365.25)
            rd = rate / 365.25
            phase = (t / P0) if rate == 0 else np.log1p(rd * t) / (P0 * rd)
            phase = phase + rng.uniform()
            sig = amp / 2 * (1 - np.cos(2 * np.pi * phase))
            ci = c.copy()
            m = ci.det.values
            newmag = ci.mag.values + np.where(m, sig, 0.0)
            gone = m & ~(newmag <= ci.lim.values)
            ci["mag"] = np.where(gone, np.nan, newmag)
            ci["det"] = m & ~gone
            di = ci[ci.use & ci.det]
            if len(di) < 60:
                out["mira_inj"].append((name, ref, amp, rate, P0, len(di), np.nan, 0, np.nan, np.nan, np.nan))
                continue
            pc, blocks = mira_blocks(di.jd.values, di.mag.values.astype(float), di.err.values.astype(float))
            if len(blocks) < 3:
                out["mira_inj"].append((name, ref, amp, rate, P0, len(di), pc, len(blocks), np.nan, np.nan, np.nan))
                continue
            mids = np.array([b[0] for b in blocks])
            pers = np.array([b[1] for b in blocks])
            truth = P0 * (1 + rate * (mids - 1940.0))
            ok = np.abs(pers - truth) <= np.maximum(10.0, 0.03 * truth)
            slope = np.polyfit(mids, pers, 1)[0]
            out["mira_inj"].append((name, ref, amp, rate, P0, len(di), pc, len(blocks), float(ok.mean()),
                                    float(slope / pers.mean()), float(np.abs(pc / P0 - 1))))
    return out


COLS = {"se_null": ["id", "set", "ref", "n", "n_faint", "z", "centre", "dur", "n_in", "faint_in"],
        "se_inj": ["id", "set", "ref", "depth", "dur_inj", "cen_inj", "n_inside", "z", "cen", "dur"],
        "bls_null": ["id", "ref", "n", "period", "snr", "duration"],
        "bls_inj": ["id", "ref", "depth", "P_inj", "D_inj", "n_in_ecl", "period", "snr", "duration"],
        "mira_inj": ["id", "ref", "amp", "rate", "P0", "n_det", "p_century", "n_blocks", "frac_blocks_ok",
                     "rate_est", "century_err"],
        "trend": ["id", "ref", "n_good", "slope_mag_per_century"]}


def tyc_check():
    from recovery_gate import load
    c, ref, det, ul = load("tyc_2505-672-1", False)
    y = np.concatenate([det.year.values, ul.year.values])
    f = np.concatenate([(det.mag > ref + FADE).values, np.ones(len(ul), bool)])
    return single_event(y, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--zp-tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-heavy", type=int, default=800)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    od = DATA / "clean" / f"inject_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    use = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    if a.limit:
        use = use.head(a.limit)
    bad = set()
    if a.zp_tag:
        ex = pd.read_parquet(DATA / "clean" / f"zp_{a.zp_tag}" / "exposures.parquet")
        bad = set(ex.loc[ex.bad, "ekey"].astype(str))
    print(f"{len(use):,} usable controls; {a.n_heavy} get BLS and Mira tests; {len(bad):,} bad exposures", flush=True)
    t = tyc_check()
    print(f"TYC 2505-672-1, smoothed score: z = {t[0]:.1f}, centre {t[1]:.2f}, {t[2]} yr, {t[4]}/{t[3]} faint",
          flush=True)
    od.mkdir(parents=True)
    jobs = [(nm, SEED + 1000 + i, i < a.n_heavy) for i, nm in enumerate(use["id"])]
    acc = {k: [] for k in COLS}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(bad,)) as ex:
        for i, out in enumerate(ex.map(job, jobs, chunksize=4)):
            for k, v in out.items():
                acc[k].extend(v)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    dfs = {k: pd.DataFrame(v, columns=COLS[k]) for k, v in acc.items()}
    for k, df in dfs.items():
        df.to_parquet(od / f"{k}.parquet", index=False)
    rep = {"n_controls": len(use), "n_heavy": min(a.n_heavy, len(use)), "n_bad_exposures": len(bad),
           "tyc_smoothed": {"z": t[0], "centre": t[1], "dur": t[2], "n_in": t[3], "faint_in": t[4]}}

    sn, si = dfs["se_null"], dfs["se_inj"]
    rep["se"] = {}
    for label in ("all", "bad_dropped"):
        z = sn.loc[sn.set == label, "z"]
        thr = {"far_1pct": float(z.quantile(0.99)), "far_0.1pct": float(z.quantile(0.999))}
        s = si[si.set == label].copy()
        overlap = np.abs(s.cen - s.cen_inj) <= (s.dur_inj + s.dur) / 2
        tab = {}
        for key, th in thr.items():
            s["rec"] = overlap & (s.z >= th)
            tab[key] = s.pivot_table(index="depth", columns="dur_inj", values="rec", aggfunc="mean").round(3)
        rep["se"][label] = {"null_median_z": float(z.median()), "thresholds": thr,
                            "frac_null_above_tyc": float((z >= t[0]).mean()),
                            "recovery_far_1pct": {str(k): v for k, v in tab["far_1pct"].to_dict().items()},
                            "recovery_far_0.1pct": {str(k): v for k, v in tab["far_0.1pct"].to_dict().items()}}
        print(f"\nsingle-event [{label}]: null median z {z.median():.2f}, 99% {thr['far_1pct']:.2f}, "
              f"99.9% {thr['far_0.1pct']:.2f}; recovery at FAR 1% (rows depth mag, columns duration yr):")
        print(tab["far_1pct"].to_string())

    tr = dfs["trend"].slope_mag_per_century.dropna()
    rep["trend"] = {"n": len(tr), "median": float(tr.median()), "p05": float(tr.quantile(0.05)),
                    "p95": float(tr.quantile(0.95)), "abs_p95": float(tr.abs().quantile(0.95)),
                    "abs_p99": float(tr.abs().quantile(0.99)), "frac_abs_gt_0.165": float((tr.abs() > 0.165).mean())}
    print(f"\nsecular trend null (mag/century): median {tr.median():+.3f}, 5-95% {tr.quantile(0.05):+.3f} to "
          f"{tr.quantile(0.95):+.3f}, |slope| 95% {tr.abs().quantile(0.95):.3f}, 99% {tr.abs().quantile(0.99):.3f}")

    bn, bi = dfs["bls_null"], dfs["bls_inj"]
    if len(bn):
        thr = float(bn.snr.quantile(0.99))
        bi = bi.copy()
        rel = bi.period / bi.P_inj
        bi["match"] = np.abs(rel - 1) < 0.01
        bi["alias"] = (np.abs(rel - 2) < 0.02) | (np.abs(rel - 0.5) < 0.005)
        bi["rec"] = bi.match & (bi.snr >= thr)
        bi["pbin"] = pd.cut(bi.P_inj, [400, 1000, 2500, 8000])
        tab = bi.pivot_table(index="depth", columns="pbin", values="rec", aggfunc="mean", observed=True).round(3)
        rep["bls"] = {"null_snr_99": thr, "null_snr_median": float(bn.snr.median()),
                      "recovery": {str(k): v for k, v in tab.to_dict().items()},
                      "match_any_snr": float(bi.match.mean()), "alias_frac": float(bi.alias.mean())}
        print(f"\nBLS: null SNR median {bn.snr.median():.1f}, 99% {thr:.1f}; recovery (rows depth, columns period d):")
        print(tab.to_string())

    mi = dfs["mira_inj"]
    if len(mi):
        j = mi.dropna(subset=["rate_est"])
        null = j[j.rate == 0]
        r95 = float(null.rate_est.abs().quantile(0.95))
        g = j.groupby(["amp", "rate"]).agg(n=("rate_est", "size"), blocks_ok=("frac_blocks_ok", "median"),
                                          rate_med=("rate_est", "median"),
                                          rate_sig=("rate_est", lambda x: 1.4826 * (x - x.median()).abs().median()),
                                          detect=("rate_est", lambda x: float((x.abs() > r95).mean())))
        rep["mira"] = {"null_abs_rate_95": r95, "null_abs_rate_99": float(null.rate_est.abs().quantile(0.99)),
                       "frac_runs_with_3_blocks": float(mi.rate_est.notna().mean()),
                       "table": g.reset_index().to_dict(orient="records")}
        print(f"\nMira: {mi.rate_est.notna().mean():.0%} of runs had >= 3 blocks; null |dlnP/dt| 95% {r95:.2e}/yr")
        print(g.to_string())
    with open(od / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
