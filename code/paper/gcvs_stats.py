import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
AGREE = 0.021
EARLY_YEAR = 1960
HARVARD = re.compile(r"\bH[ABC]\b|Harvard|BHarO|AnHar|HarCi|HarAB")


def load_refs():
    refs = {}
    for ln in open(HOME / "reference" / "gcvs" / "refs.dat", encoding="latin-1"):
        if len(ln) > 7 and ln[:5].strip():
            refs[ln[:5]] = (refs.get(ln[:5], "") + " " + ln[7:].strip()).strip()
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = HOME / "paper" / f"gcvs_mira_{a.tag}"
    g = pd.read_csv(od / "gcvs_mira.csv")
    refs = load_refs()
    g["ref1"] = g.gcvs_refs.astype(str).str.split().str[0].str.zfill(5)
    g["ref1_text"] = g.ref1.map(lambda r: refs.get(r, ""))
    g["ref1_year"] = g.ref1_text.map(lambda t: float(m.group(0)) if (m := re.search(r"\b(18|19|20)\d\d\b", t)) else np.nan)
    g["harvard"] = g.ref1_text.map(lambda t: bool(HARVARD.search(t)))
    g["has_p"] = g.gcvs_period_d.notna()
    g["early_ref"] = g.has_p & (g.ref1_year < EARLY_YEAR)
    g["agree_early"] = g.early_ref & (g.gcvs_vs_early.abs() <= AGREE)
    g["gcvs_vs_late"] = g.gcvs_period_d / g.p_late_d - 1
    g["half"] = g.has_p & ((g.gcvs_period_d * 2 / g.p_early_d - 1).abs() <= AGREE)

    def summ(d):
        return {"n": int(len(d)), "gcvs_match": int((d.n_gcvs > 0).sum()), "gcvs_period": int(d.has_p.sum()),
                "early_ref": int(d.early_ref.sum()), "early_agree": int(d.agree_early.sum()),
                "early_agree_harvard": int((d.agree_early & d.harvard).sum()),
                "early_disagree": d.loc[d.early_ref & ~d.agree_early, "name"].tolist(),
                "half_of_early": d.loc[d.half, "name"].tolist()}

    out = {"all": summ(g), **{f"tier_{t}": summ(g[g.tier == t]) for t in sorted(g.tier.unique())}}
    (od / "gcvs_stats.json").write_text(json.dumps(out, indent=1))
    cols = ["rank", "tier", "name", "gcvs_name", "gcvs_period_d", "p_early_d", "p_late_d", "p_gaia_d", "gcvs_vs_early",
            "gcvs_vs_late", "ref1", "ref1_year", "harvard", "early_ref", "agree_early", "ref1_text"]
    g[cols].to_csv(od / "gcvs_stars.csv", index=False)
    print(json.dumps(out, indent=1))
    pd.set_option("display.width", 250)
    e = g[g.early_ref].copy()
    e["ref1_text"] = e.ref1_text.str[:45]
    print(e[cols].round(3).to_string())


if __name__ == "__main__":
    main()
