import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "search"))
from mira_triage import ztf_fetch, ztf_period

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch" / "search"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3_2026-12-15")
    a = ap.parse_args()
    sd = DATA / f"mira_{a.tag}"
    fo = sd / "triage_ztf_refetch_2026-12-15.csv"
    if fo.exists():
        sys.exit(f"{fo} exists")
    z = pd.read_csv(sd / "triage_ztf.csv")
    co = pd.read_csv(sd / "tierABC_coords.csv")[["id", "ra", "dec"]]
    todo = z[z.note.fillna("").str.startswith("error")].merge(co, on="id")
    rows = []
    for r in todo.itertuples():
        try:
            p, y, n, band = ztf_period(ztf_fetch(r.id, r.ra, r.dec), r.p_gaia)
            note = "" if n else "under 40 good points"
        except Exception as e:
            p, y, n, band, note = np.nan, np.nan, 0, "", f"error: {str(e)[:60]}"
        rows.append({"rank": r.rank, "id": r.id, "tier": r.tier, "P_ztf": p, "Y_ztf": y, "n_ztf": n, "band": band,
                     "note": note, "P_late": r.P_late, "p_gaia": r.p_gaia, "rate_dd": r.rate_dd,
                     "ztf_continues": bool(np.sign(p - r.P_late) == np.sign(r.rate_dd)) if n else False})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(fo, index=False)
    print(f"-> {fo}")


if __name__ == "__main__":
    main()
