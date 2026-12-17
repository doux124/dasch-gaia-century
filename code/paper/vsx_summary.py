import argparse
import json
import pathlib

import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data" / "paper"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = HOME / f"vsx_{a.tag}"
    out = od / "summary_independent.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    v = pd.read_csv(od / "vsx.csv")
    gaia_named = v.vsx_name.fillna("").str.match(r"Gaia DR\d")
    ind = (v.n_vsx > 0) & ~gaia_named
    indp = ind & v.vsx_period_d.notna()
    known = v.known_variable_outside_gaia.astype(bool)
    cent = v.p_century_d.notna()
    eq = v.equal_eclipses_gaia_model.astype(bool)
    newcand = ~known & ~ind
    cls = v.vsx_class.where(indp)
    s = {
        "n": int(len(v)),
        "in_vsx_any": int((v.n_vsx > 0).sum()),
        "in_vsx_gaia_named_only": int(gaia_named.sum()),
        "in_vsx_independent": int(ind.sum()),
        "independent_vsx_period": int(indp.sum()),
        "independent_class_counts": cls.value_counts().to_dict(),
        "independent_other_dev_lt_1pct": int(((cls == "other") & (v.vsx_frac_dev < 0.01)).sum()),
        "independent_other_dev_lt_5pct": int(((cls == "other") & (v.vsx_frac_dev < 0.05)).sum()),
        "independent_agree_median_frac_dev": float(v.vsx_frac_dev[cls == "1"].median()),
        "simbad_unknown": int((~known).sum()),
        "simbad_unknown_vsx_independent": int((~known & ind).sum()),
        "simbad_unknown_vsx_independent_period": int((~known & indp).sum()),
        "simbad_unknown_vsx_gaia_named": int((~known & gaia_named).sum()),
        "simbad_unknown_not_in_vsx": int((~known & (v.n_vsx == 0)).sum()),
        "no_independent_entry": int(newcand.sum()),
        "no_independent_entry_with_century_period": int((newcand & cent).sum()),
        "no_independent_entry_equal_eclipses": int((newcand & eq).sum()),
        "equal_eclipses": int(eq.sum()),
        "equal_eclipses_indep_vsx_class": cls[eq].value_counts(dropna=False).to_dict(),
        "class2_indep_equal_eclipse_flag": int(((cls == "2") & eq).sum()),
        "class2_indep_total": int((cls == "2").sum()),
        "class2_indep_simbad_unknown": int(((cls == "2") & ~known).sum()),
        "sep_gt_3arcsec": int((v.vsx_sep_arcsec > 3).sum()),
    }
    out.write_text(json.dumps(s, indent=2, default=str))
    print(json.dumps(s, indent=2, default=str))
    cols = ["name", "vsx_name", "vsx_type", "vsx_period_d", "p_century_d", "vsx_class", "vsx_frac_dev",
            "equal_eclipses_gaia_model", "period_verdict"]
    print("\nIndependent VSX period at half ours (class 2):")
    print(v[cls == "2"][cols].to_string())


if __name__ == "__main__":
    main()
