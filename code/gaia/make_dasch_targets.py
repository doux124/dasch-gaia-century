import argparse
import os
import sys

import numpy as np
import pandas as pd

ORDERS = {
    "A1": lambda d: d.assign(_g=np.select([d.frequency < 0.01, d.frequency < 0.0333], [0, 1], 2),
                             _k=-d.derived_primary_ecl_depth.fillna(0)).sort_values(["_g", "_k"]),
}


def to_j2000(d):
    dt = 2000.0 - d["ref_epoch"].astype(float)
    pmra = d["pmra"].astype(float).fillna(0.0)
    pmdec = d["pmdec"].astype(float).fillna(0.0)
    cosd = np.cos(np.radians(d["dec"].astype(float))).clip(lower=1e-6)
    ra = (d["ra"] + pmra * dt / 3.6e6 / cosd) % 360.0
    dec = d["dec"] + pmdec * dt / 3.6e6
    shift = np.hypot(pmra, pmdec) * np.abs(dt) / 1000.0
    return ra, dec, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--tier", required=True)
    ap.add_argument("--order", help="key in ORDERS (default: the tier name)")
    ap.add_argument("--gmag", default="g_median", help="G column used when BP is missing")
    ap.add_argument("--positions", help="positions_by_id.py output to merge on source_id")
    a = ap.parse_args()

    d = pd.read_parquet(a.inp)
    d.columns = d.columns.str.lower()
    if a.positions:
        pos = pd.read_parquet(a.positions)
        pos.columns = pos.columns.str.lower()
        n0 = len(d)
        d = d.merge(pos, on="source_id", how="inner", suffixes=("", "_pos"))
        if len(d) < n0:
            print(f"note: {n0 - len(d)} stars had no position row and are left out")
    order = ORDERS.get(a.order or a.tier)
    if order is not None:
        d = order(d)
    elif "rank" in d:
        d = d.sort_values("rank")
    ra, dec, shift = to_j2000(d)
    if (np.abs(dec) > 90).any():
        sys.exit("a shifted declination left [-90, 90]; check the proper motions near the poles")
    bp = d["phot_bp_mean_mag"] if "phot_bp_mean_mag" in d else pd.Series(np.nan, index=d.index)
    mag = bp.where(bp.notna(), d[a.gmag])
    out = pd.DataFrame({"id": "gdr4_" + d["source_id"].astype("int64").astype(str),
                        "ra": ra.map(lambda v: f"{v:.7f}"), "dec": dec.map(lambda v: f"{v:.7f}"),
                        "mag": mag.map(lambda v: f"{v:.2f}" if np.isfinite(v) else ""),
                        "tier": a.tier, "rank": np.arange(1, len(d) + 1),
                        "epoch_shift_arcsec": shift.map(lambda v: f"{v:.2f}")})
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; lists are never overwritten")
    part = a.out + ".part"
    with open(part, "x", newline="") as fh:
        out.to_csv(fh, index=False)
    os.rename(part, a.out)
    print(f"{a.tier}: {len(out):,} targets -> {a.out}; epoch shift median {np.median(shift):.2f}\" , "
          f"{(shift > 3).sum()} over 3\", max {shift.max():.1f}\"")


if __name__ == "__main__":
    main()
