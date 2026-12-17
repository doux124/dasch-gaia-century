import argparse
import pathlib

import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
P = HOME / "paper"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = P / f"release_{a.tag}"
    if od.exists():
        raise SystemExit(f"{od} exists; use a new tag")
    eb = pd.read_csv(P / "release_v4_2026-12-12" / "eb_century_ephemerides.csv")
    mi = pd.read_csv(P / "release_v4_2026-12-12" / "mira_period_changes.csv")
    v = pd.read_csv(P / "vsx_v1_2026-12-12" / "vsx.csv")
    g = pd.read_csv(P / "gcvs_mira_v2_2026-12-12" / "gcvs_mira.csv")

    gd = v.vsx_name.fillna("").str.match(r"Gaia DR\d")
    v["vsx_gaia_derived"] = gd.astype(object).where(v.n_vsx > 0, None)
    v["vsx_period_ratio"] = v.vsx_class.where((v.n_vsx > 0) & ~gd)
    keep = ["gaia_dr4_source_id", "vsx_name", "vsx_type", "vsx_period_d", "vsx_sep_arcsec", "vsx_gaia_derived",
            "vsx_period_ratio"]
    eb = eb.merge(v[keep], on="gaia_dr4_source_id", how="left")
    assert len(eb) == 397

    refs = {}
    for ln in open(HOME / "reference" / "gcvs" / "refs.dat", encoding="latin-1"):
        refs.setdefault(ln[:5], ln[7:].strip())
    g["gcvs_ref1"] = g.gcvs_refs.astype(str).str.split().str[0]
    g["gcvs_period_ref"] = g.gcvs_ref1.map(lambda r: refs.get(r, ""))
    gk = g[["rank", "gcvs_name", "gcvs_type", "gcvs_period_d", "gcvs_epoch_jd", "gcvs_period_ref"]]
    mi = mi.merge(gk, on="rank", how="left")
    assert len(mi) == 46

    od.mkdir(parents=True)
    eb.to_csv(od / "eb_century_ephemerides.csv", index=False)
    mi.to_csv(od / "mira_period_changes.csv", index=False)
    print(od, eb.shape, mi.shape)


if __name__ == "__main__":
    main()
