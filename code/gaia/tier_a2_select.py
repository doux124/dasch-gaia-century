import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

OUT_DIR = pathlib.Path.home() / "r1-gaia-data" / "gaia_dr4"


def flag(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--keff", type=float, default=3.0)
    a = ap.parse_args()

    pq, meta = OUT_DIR / f"{a.out}.parquet", OUT_DIR / f"{a.out}.meta.json"
    if pq.exists() or meta.exists():
        sys.exit(f"{pq.name} exists; outputs are never overwritten")
    d = pd.concat([pd.read_parquet(f) for f in a.inp], ignore_index=True)
    d.columns = d.columns.str.lower()
    d = d.drop_duplicates("source_id")
    counts = {"input": len(d)}

    d["depth_g"] = d["max_mag_g_fov"] - d["median_mag_g_fov"]
    d["k_eff"] = d["num_selected_g_fov"] / d["skewness_mag_g_fov"] ** 2
    keep = d["k_eff"] >= a.keff
    counts["after_k_eff"] = int(keep.sum())
    bp_ok = d["skewness_mag_bp"].isna() | (d["skewness_mag_bp"] > 0.5)
    rp_ok = d["skewness_mag_rp"].isna() | (d["skewness_mag_rp"] > 0.5)
    keep &= bp_ok & rp_ok
    counts["after_bp_rp"] = int(keep.sum())
    other = flag(d["in_vari_short_timescale"]) | flag(d["in_vari_agn"]) | flag(d["in_vari_microlensing"])
    keep &= ~other
    counts["after_other_classes"] = int(keep.sum())

    k = d[keep].copy()
    k["is_yso"] = flag(k["in_vari_yso"])
    k = k.sort_values(["is_yso", "depth_g"], ascending=[True, False])
    counts["yso_in_kept"] = int(k["is_yso"].sum())
    k = k.head(a.cap)
    k["rank"] = np.arange(1, len(k) + 1)
    counts["kept"] = len(k)
    k.to_parquet(pq, index=False)
    meta.write_text(json.dumps({"inputs": a.inp, "cap": a.cap, "k_eff_min": a.keff, "counts": counts,
                                "depth_g_quantiles": k["depth_g"].quantile([.1, .5, .9]).round(3).to_dict()}, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
