import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "paper"))
from vsx_check import fetch, parse

import os

OD = pathlib.Path.home() / "r1-gaia-data" / "ml" / f"fade_{os.environ.get('R1_FADE_TAG', 'v1')}"


def main():
    every = "--all" in sys.argv
    s = pd.read_csv(OD / ("targets.csv" if every else "screen_bp.csv"))
    st = pd.read_parquet(pathlib.Path.home() / "r1-gaia-data" / "ml" / "rows_v1" / "stars.parquet",
                         columns=["id", "ra", "dec", "G", "bp_rp", "depth_g"])
    s = s.merge(st, on="id", how="left")
    raw = OD.parent / "fade_v1" / "vsx_raw"
    raw.mkdir(exist_ok=True)
    rows = []
    for r in s.itertuples():
        t, _ = parse(fetch(r.id, r.ra, r.dec, raw))
        if len(t):
            x = t.iloc[0]
            rows.append({"id": r.id, "vsx_name": x.get("Name"), "vsx_type": x.get("Type"), "vsx_period": x.get("Period"),
                         "vsx_sep": x.get("_r")})
        else:
            rows.append({"id": r.id})
    v = s.merge(pd.DataFrame(rows), on="id", how="left")
    v.to_csv(OD / ("fade_vsx_all.csv" if every else "fade_vsx.csv"), index=False)
    if every:
        return
    cols = ["id", "pass_v1", "pass_bp", "keep_bpwin", "z_bp", "cen_bp", "dur_bp", "G", "bp_rp", "depth_g", "vsx_name",
            "vsx_type", "vsx_period"]
    pd.set_option("display.width", 250)
    print(v.sort_values(["keep_bpwin", "z_bp"], ascending=False)[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
