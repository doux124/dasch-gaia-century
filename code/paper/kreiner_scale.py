import argparse
import hashlib
import pathlib

import numpy as np
import pandas as pd

P = pathlib.Path.home() / "r1-gaia-data" / "paper"
SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)
KREINER = "2004AcA....54..207K"
MAD_TO_SD = 0.6745


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eb", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--n-boot", type=int, default=200_000)
    a = ap.parse_args()
    c = pd.read_parquet(P / f"eb_catalogue_{a.eb}" / "catalogue.parquet")
    c = c.merge(pd.read_csv(P / f"eb_period_check_{a.check}" / "flags.csv"), on="id", how="left", validate="one_to_one")
    k = c[c.P_cent.notna() & c.lit_bibcode.eq(KREINER)]
    ratio = k.P_cent / k.P_lit
    k = k[np.abs(ratio / np.rint(ratio).clip(1, 3) - 1) < 0.002]
    z = (np.abs(k.P_cent - k.P_lit * np.rint(k.P_cent / k.P_lit)) / k.P_cent_err).values
    scale = np.median(z) / MAD_TO_SD
    rng = np.random.default_rng(SEED)
    boot = np.median(z[rng.integers(0, len(z), (a.n_boot, len(z)))], axis=1) / MAD_TO_SD
    lo, hi = np.quantile(boot, [0.05, 0.95])
    line = f"{scale:.7f} n={len(z)} median={np.median(z):.2f} boot90={lo:.1f}-{hi:.1f}"
    (P / "kreiner_scale.txt").write_text(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
