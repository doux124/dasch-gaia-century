import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

OUT_DIR = pathlib.Path.home() / "r1-gaia-data" / "gaia_dr4"


def first(v):
    try:
        return float(v[0]) if v is not None and len(v) else np.nan
    except TypeError:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--amp", type=float, default=0.2)
    a = ap.parse_args()

    pq, meta = OUT_DIR / f"{a.out}.parquet", OUT_DIR / f"{a.out}.meta.json"
    if pq.exists() or meta.exists():
        sys.exit(f"{pq.name} exists; outputs are never overwritten")
    d = pd.read_parquet(a.inp)
    d.columns = d.columns.str.lower()
    d = d.drop_duplicates("source_id")
    d["amp_g_main"] = d["model_g_amplitude"].map(first)
    f1 = d["model_phot_frequency"].map(first)
    d["period_main_d"] = np.where(f1 > 0, 1.0 / f1, np.nan)
    k = d[d["amp_g_main"] > a.amp].sort_values("amp_g_main", ascending=False).copy()
    k["rank"] = np.arange(1, len(k) + 1)
    k.to_parquet(pq, index=False)
    counts = {"input": len(d), "kept": len(k), "no_amplitude": int(d["amp_g_main"].isna().sum())}
    meta.write_text(json.dumps({"input": a.inp, "amp_min": a.amp, "counts": counts,
                                "period_quantiles_d": k["period_main_d"].quantile([.1, .5, .9]).round(1).to_dict(),
                                "amp_quantiles": k["amp_g_main"].quantile([.1, .5, .9]).round(2).to_dict()}, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
