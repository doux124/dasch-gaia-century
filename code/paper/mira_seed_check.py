import argparse
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

CODE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "clean"))
sys.path.insert(0, str(CODE / "search"))
from astropy.timeseries import LombScargle
from dasch_clean import clean, read_raw
from mira_lib import EPOCHS, JD_1900, MIN_BLOCK

HOME = pathlib.Path.home() / "r1-gaia-data"
SEARCH = HOME / "dasch" / "search" / "mira_v2_2026-12-06"
OUT = HOME / "paper" / "mira_seed_check_v1_2026-12-15"
SEEDS = range(SEED, SEED + 10)


def era_boot(jd, mag, err, p_gaia, rng, n_boot):
    lo, hi = 0.75 * p_gaia, 1.25 * p_gaia
    freq = np.linspace(1 / hi, 1 / lo, 5000)
    p = float(1 / freq[int(np.argmax(LombScargle(jd, mag, err).power(freq)))])
    b = []
    for _ in range(n_boot):
        k = rng.integers(0, len(jd), len(jd))
        b.append(1 / freq[int(np.argmax(LombScargle(jd[k], mag[k], err[k]).power(freq)))])
    return p, np.asarray(b)


def job(args):
    sid, ref, p_gaia, seed_paper = args
    c = clean(read_raw(HOME / "dasch" / "lc" / f"{sid}.csv.gz"), ref)
    d = c[c.use & c.det]
    jd, mag, err = d.jd.values, d.mag.values.astype(float), d.err.values.astype(float)
    yr = 1900.0 + (jd - JD_1900) / 365.25
    out = {"id": sid}
    for lab, a, b in EPOCHS:
        m = (yr >= a) & (yr < b)
        if m.sum() < MIN_BLOCK:
            continue
        sds = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            if lab == "late":
                me = (yr < 1953.0)
                if me.sum() >= MIN_BLOCK:
                    era_boot(jd[me], mag[me], err[me], p_gaia, rng, 20)
            p, bt = era_boot(jd[m], mag[m], err[m], p_gaia, rng, 20)
            sds.append(np.std(bt) / p)
        p, bt = era_boot(jd[m], mag[m], err[m], p_gaia, np.random.default_rng(SEED + 1000), 200)
        mad = 1.4826 * np.median(np.abs(bt - np.median(bt))) / p
        out.update({f"P_{lab}": p, f"sd20_med_{lab}": float(np.median(sds)), f"ok20_frac_{lab}": float(np.mean(np.array(sds) < 0.01)),
                    f"sd200_{lab}": float(np.std(bt) / p), f"mad200_{lab}": float(mad),
                    f"far2pct_{lab}": float(np.mean(np.abs(bt / p - 1) > 0.02))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if OUT.exists():
        sys.exit(f"{OUT} exists; outputs are never overwritten")
    cand = pd.read_csv(SEARCH / "candidates_v3.csv")
    c46 = cand[cand.tier.isin(["A", "B", "C"])]
    st = pd.read_parquet(SEARCH / "stars.parquet")[["id", "ref_mag", "p_gaia"]]
    t = c46[["id", "tier"]].merge(st, on="id")
    jobs = list(zip(t.id, t.ref_mag.astype(float), t.p_gaia.astype(float), range(len(t))))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs))
    r = t.merge(pd.DataFrame(rows), on="id")
    r["ok20_both_frac"] = np.minimum(r.ok20_frac_early, r.ok20_frac_late)
    r["robust_ok"] = (r.mad200_early < 0.01) & (r.mad200_late < 0.01)
    OUT.mkdir(parents=True)
    r.to_csv(OUT / "per_star.csv", index=False)
    summ = {"n": len(r), "ok20_all_seeds": int((r.ok20_both_frac == 1).sum()),
            "ok20_under_half_of_seeds": int((r.ok20_both_frac < 0.5).sum()),
            "robust_ok": int(r.robust_ok.sum()),
            "robust_ok_by_tier": r.groupby("tier").robust_ok.agg(["sum", "size"]).to_dict()}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(r[["id", "tier", "P_early", "P_late", "ok20_frac_early", "ok20_frac_late", "mad200_early", "mad200_late",
             "far2pct_early", "far2pct_late"]].round(4).to_string())


if __name__ == "__main__":
    main()
