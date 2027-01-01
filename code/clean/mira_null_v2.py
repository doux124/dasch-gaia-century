import argparse
import hashlib
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "search"))
from injection import load_control
from mira_jitter import AMP, cycles
from mira_lib import JD_1900, measure_v2
from mira_rank_v2 import reliable, rsd

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
SEARCH_TAG = "v3_2026-12-15"
PAPER_THR = 3.6384e-4
PBINS = [100, 200, 250, 300, 350, 400, 500, 1500]


def base_periods(search_tag):
    st = pd.read_parquet(DATA / "search" / f"mira_{search_tag}" / "stars.parquet")
    base = st[(st.error == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2)
              & (st.gaia_rel_err < 0.02)].copy()
    return base


def job(args):
    name, seed, sigmas, rates, periods = args
    rng = np.random.default_rng(seed)
    c, ref = load_control(name)
    jd = c.jd.values
    out = []
    for sigma, rate in [(s, 0.0) for s in sigmas] + [(0.02, r) for r in rates]:
        P0 = float(rng.choice(periods))
        st, ln = cycles(jd.min(), jd.max(), P0, rate, sigma, rng)
        i = np.clip(np.searchsorted(st, jd, "right") - 1, 0, len(st) - 1)
        phase = (jd - st[i]) / ln[i]
        sig = AMP / 2 * (1 - np.cos(2 * np.pi * phase))
        m = c.det.values
        newmag = c.mag.values + np.where(m, sig, 0.0)
        keep = c.use.values & m & (newmag <= c.lim.values)
        ys = 1900.0 + (st - JD_1900) / 365.25
        g = (ys >= 2014.5) & (ys < 2020.0)
        p_gaia = float(ln[g].mean()) if g.any() else P0 * (1 + rate * 77)
        rec = {"id": name, "sigma": sigma, "rate_inj": rate, "P0": P0, "p_gaia": p_gaia, "n_det": int(keep.sum())}
        if keep.sum() >= 60:
            rec.update(measure_v2(jd[keep], newmag[keep], c.err.values[keep].astype(float), p_gaia,
                                  int(rng.integers(0, 2**31)), 200, "mad"))
        out.append(rec)
    return out


def run_scan(a, od):
    fo = od / f"runs_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    base = base_periods(a.search_tag)
    periods = base.p_gaia.dropna().values
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    use = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sigmas = tuple(float(x) for x in a.sigmas.split(","))
    rates = (3e-4, -3e-4, 1e-3, -1e-3) if a.power else ()
    jobs = [(nm, SEED + 70_000_000 + 1000 * i + d, sigmas, rates if d == 0 else (), periods)
            for i, nm in enumerate(use["id"]) for d in range(a.draws)]
    jobs = jobs[a.part::a.nparts]
    print(f"part {a.part}: {len(jobs):,} control draws, sigmas {sigmas}, power {bool(rates)}, "
          f"{len(periods):,} base periods (median {np.median(periods):.0f} d)", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(job, jobs, chunksize=2)):
            rows.extend(r)
            if (k + 1) % 500 == 0:
                print(f"  {k + 1:,} done", flush=True)
    pd.DataFrame(rows).to_parquet(fo, index=False)
    print(f"-> {fo}", flush=True)


def weighted_quantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, x))


def run_report(a, od):
    df = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("runs_*.parquet"))], ignore_index=True)
    for era in ("early", "late"):
        df[f"rel_{era}"] = reliable(df, era)
    df["both"] = df.rel_early & df.rel_late
    df["rate_dd"] = np.log(df.P_late / df.P_early) / (df.Y_late - df.Y_early)
    base = base_periods(a.search_tag)
    for era in ("early", "late"):
        base[f"rel_{era}"] = reliable(base, era)
    base["both"] = base.rel_early & base.rel_late
    base["rate_dd"] = np.log(base.P_late / base.P_early) / (base.Y_late - base.Y_early)
    real = base[base.both].copy()
    med_dd = float(real.rate_dd.median())
    real["x"] = (real.rate_dd - med_dd).abs()
    real["pbin"] = pd.cut(real.p_gaia, PBINS)
    rng = np.random.default_rng(SEED)
    rep = {"n_runs": len(df), "n_real_both": len(real), "real_median_period": float(real.p_gaia.median()),
           "pop_median_dd": med_dd, "paper_threshold": PAPER_THR,
           "real_passes_at_paper_thr": int((real.x > PAPER_THR).sum()), "sigma": {}}
    rows = []
    for sigma, d in df[df.rate_inj == 0].groupby("sigma"):
        nb = d[d.both].copy()
        nb["pbin"] = pd.cut(nb.p_gaia, PBINS)
        rs = real.pbin.value_counts(normalize=True)
        ns = nb.pbin.value_counts(normalize=True)
        nb["w"] = (rs / ns).reindex(nb.pbin).fillna(0).values
        x = nb.rate_dd.abs().values
        thr_w = weighted_quantile(x, nb.w.values, 0.99)
        thr_u = float(np.quantile(x, 0.99))
        def expected(thr, nbx):
            tail = nbx.assign(t=nbx.rate_dd.abs() > thr).groupby("pbin", observed=False).t.mean()
            return float((real.pbin.value_counts().reindex(tail.index).fillna(0) * tail.fillna(0)).sum())
        boots = []
        for _ in range(a.nboot):
            bb = nb.iloc[rng.integers(0, len(nb), len(nb))]
            boots.append((weighted_quantile(bb.rate_dd.abs().values, bb.w.values, 0.99), expected(PAPER_THR, bb)))
        boots = np.array(boots)
        e_paper = expected(PAPER_THR, nb)
        e_new = expected(thr_w, nb)
        rep["sigma"][str(sigma)] = {
            "n_null_runs": len(d), "n_null_both": len(nb), "share_both": float(d.both.mean()),
            "thr99_unweighted": thr_u, "thr99_period_weighted": thr_w,
            "thr99_weighted_boot90": [float(np.quantile(boots[:, 0], 0.05)), float(np.quantile(boots[:, 0], 0.95))],
            "expected_false_at_paper_thr": e_paper,
            "expected_false_at_paper_thr_boot90": [float(np.quantile(boots[:, 1], 0.05)),
                                                  float(np.quantile(boots[:, 1], 0.95))],
            "real_passes_at_weighted_thr": int((real.x > thr_w).sum()),
            "expected_false_at_weighted_thr": e_new,
            "real_passes_at_thr_boot_lo": int((real.x > np.quantile(boots[:, 0], 0.95)).sum()),
            "real_passes_at_thr_boot_hi": int((real.x > np.quantile(boots[:, 0], 0.05)).sum()),
            "null_rsd": rsd(nb.rate_dd), "null_rsd_weighted_approx": rsd(nb.sample(
                len(nb), replace=True, weights=nb.w, random_state=SEED).rate_dd) if nb.w.sum() > 0 else np.nan,
        }
        for pb, g in nb.groupby("pbin", observed=False):
            rr = real[real.pbin == pb]
            rows.append({"sigma": sigma, "pbin": str(pb), "n_null": len(g), "null_rsd": rsd(g.rate_dd) if len(g) > 5 else np.nan,
                         "null_tail_paper_thr": float((g.rate_dd.abs() > PAPER_THR).mean()) if len(g) else np.nan,
                         "n_real": len(rr), "real_rsd": rsd(rr.rate_dd) if len(rr) > 5 else np.nan,
                         "real_pass_paper_thr": int((rr.x > PAPER_THR).sum())})
    rep["real_rsd"] = rsd(real.rate_dd)
    pw = {}
    thr2 = rep["sigma"].get("0.02", {}).get("thr99_period_weighted", PAPER_THR)
    for rate, d in df[(df.rate_inj != 0) & (df.sigma == 0.02)].groupby("rate_inj"):
        hit = (d.rate_dd * np.sign(rate) > thr2) & d.both
        hitp = (d.rate_dd * np.sign(rate) > PAPER_THR) & d.both
        pw[f"{rate:+.0e}"] = {"n": len(d), "share_both": float(d.both.mean()),
                              "detected_given_both": float(hit[d.both].mean()) if d.both.any() else np.nan,
                              "detected_all_runs": float(hit.mean()),
                              "detected_given_both_paper_thr": float(hitp[d.both].mean()) if d.both.any() else np.nan}
    rep["power_2pct"] = pw
    pd.DataFrame(rows).to_csv(od / "by_period.csv", index=False)
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    print(pd.DataFrame(rows).round(6).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "report"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--search-tag", default=SEARCH_TAG)
    ap.add_argument("--sigmas", default="0.015,0.02,0.025,0.03")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=8)
    ap.add_argument("--nboot", type=int, default=500)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = DATA / "clean" / f"mira_null_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    {"scan": run_scan, "report": run_report}[a.mode](a, od)


if __name__ == "__main__":
    main()
