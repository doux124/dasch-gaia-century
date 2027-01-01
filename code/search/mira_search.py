import argparse
import hashlib
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from dasch_clean import clean, read_raw
from mira_lib import measure, measure_v2

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

HOME = pathlib.Path.home() / "r1-gaia-data"
DATA = HOME / "dasch"


def job(args):
    sid, ref, p_gaia, seed, n_boot, spread = args
    try:
        c = clean(read_raw(DATA / "lc" / f"{sid}.csv.gz"), ref)
    except Exception as e:
        return {"id": sid, "error": str(e)[:200]}, []
    d = c[c.use & c.det]
    bf = d.bflags.fillna(0).astype(np.int64).to_numpy()
    af = d.aflags.fillna(0).astype(np.int64).to_numpy()
    sat = float((((bf >> 2) | (bf >> 10) | (bf >> 20) | (af >> 29)) & 1).mean()) if len(d) else np.nan
    row = {"id": sid, "n_det": len(d), "sat_frac": sat, "p_gaia": p_gaia,
           "plate_amp": float(d.mag.quantile(0.95) - d.mag.quantile(0.05)) if len(d) else np.nan,
           "n_series20": int((d.series.value_counts() >= 20).sum()), "error": ""}
    if len(d) < 60:
        row["error"] = "under 60 detections"
        return row, []
    r = measure(d.jd.values, d.mag.values.astype(float), d.err.values.astype(float), p_gaia)
    bl = [(sid, "indep", *b) for b in r.pop("blocks_indep")] + [(sid, "over", *b) for b in r.pop("blocks_over")]
    row.update(r)
    row.update(measure_v2(d.jd.values, d.mag.values.astype(float), d.err.values.astype(float), p_gaia, seed,
                          n_boot, spread))
    return row, bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--robust", action="store_true", help="era spread = 1.4826 x MAD of 200 bootstrap periods")
    ap.add_argument("--spread-all", action="store_true",
                    help="200 resamples; save the SD, MAD and central-90% spreads of each era (boot_<era> = SD)")
    ap.add_argument("--seed-offset", type=int, default=0)
    a = ap.parse_args()
    n_boot, spread = (200, "all") if a.spread_all else (200, "mad") if a.robust else (20, "sd")
    od = DATA / "search" / f"mira_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    sel = pd.read_parquet(HOME / "gaia_dr4" / "tier_b_sel_2026-12-02.parquet")
    sel.columns = sel.columns.str.lower()
    sel["id"] = "gdr4_" + sel.source_id.astype("int64").astype(str)
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_2026-12-04.parquet")
    sel["gaia_rel_err"] = [float(fe[np.argmin(np.abs(1 / np.asarray(f) - pm))] * pm) if f is not None and len(f) else np.nan
                           for f, fe, pm in zip(sel.model_phot_frequency, sel.model_phot_frequency_error, sel.period_main_d)]
    t = sm[(sm.n_det_good >= 50) & (sm.n_decades5 >= 4)].merge(
        sel[["id", "period_main_d", "amp_g_main", "model_g_mean_mag", "chemical_type", "score_lpv",
             "gaia_rel_err"]], on="id")
    t = t[(t.period_main_d >= 100) & (t.period_main_d <= 1500)].reset_index(drop=True)
    if a.limit:
        t = t.head(a.limit)
    print(f"{len(t):,} Tier B stars to measure", flush=True)
    od.mkdir(parents=True)
    rows, bls = [], []
    jobs = [(i, r, p, SEED + k + a.seed_offset, n_boot, spread) for k, (i, r, p) in
            enumerate(zip(t["id"], t["ref_mag"].astype(float), t["period_main_d"].astype(float)))]
    print(f"bootstrap: {n_boot} resamples, spread {spread}, seed offset {a.seed_offset}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (row, bl) in enumerate(ex.map(job, jobs, chunksize=8)):
            rows.append(row)
            bls.extend(bl)
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    st = pd.DataFrame(rows).merge(t[["id", "amp_g_main", "model_g_mean_mag", "chemical_type", "score_lpv", "gaia_rel_err",
                                     "ref_mag", "n_det_good"]], on="id", how="left")
    st["mira_like"] = st.amp_g_main >= 0.75
    st.to_parquet(od / "stars.parquet", index=False)
    pd.DataFrame(bls, columns=["id", "kind", "mid_year", "period", "power", "n"]).to_parquet(od / "blocks.parquet",
                                                                                            index=False)
    ok = st[st.rate.notna()]
    print(f"{len(ok):,} stars with >= 3 independent blocks ({ok.mira_like.sum():,} Mira-like)")
    print("anchor:", st.anchor.value_counts().to_dict())
    for lab, g in ok.groupby("mira_like"):
        print(f"mira_like={lab}: median rate {g.rate.median():+.2e}, robust sd "
              f"{1.4826 * (g.rate - g.rate.median()).abs().median():.2e}, |rate| 95% {g.rate.abs().quantile(0.95):.2e}")
    print(f"-> {od}")


if __name__ == "__main__":
    main()
