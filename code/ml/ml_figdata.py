import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

import ml_common as mc
from ml_eb import load_rows

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

EXAMPLES = {
    "gdr4_2134785804823841536": "mira V391 Cyg", "gdr4_1976303298319464576": "mira LX Cyg",
    "gdr4_2161655188947776000": "mira W Dra", "gdr4_1863235466757446528": "mira V373 Cyg",
    "gdr4_6074408844166501760": "fade UW Cen", "gdr4_4108821596706832000": "fade GV Oph",
    "gdr4_4273215283809210112": "fade VV Ser", "gdr4_145209618758377856": "fade HQ Tau",
    "gdr4_486689205611050496": "fade no VSX entry", "gdr4_5795404504440710784": "fade S Aps",
    "gdr4_5992529686406981248": "fade QS Nor", "gdr4_4656300596812752896": "fade OGLE-LMC-LPV-02510",
    "gdr4_4661329488170008448": "fade EROS2-LMC-RCB-3",
    "gdr4_5394927765039143552": "fade UX Ant", "gdr4_3209539488764556416": "fade EZ Ori",
    "gdr4_4514355466770931328": "fade SV Sge", "gdr4_2059146482968516736": "fade ZTF J201006.40+360828.8",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--mira-tag", default="v1")
    ap.add_argument("--eb-tag", default="v1")
    ap.add_argument("--learn-tag", default="v1", help="eb_<eb-tag>/learn_<learn-tag>/targets.csv")
    ap.add_argument("--plate-tag", default="v1", help="plate-model predictions joined to the rows")
    ap.add_argument("--n-controls", type=int, default=12)
    a = ap.parse_args()
    od = mc.ML / f"figdata_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists")
    od.mkdir(parents=True)
    stars = pd.read_parquet(mc.ML / "rows_v1" / "stars.parquet")
    ex = stars[stars.id.isin(EXAMPLES)].assign(role=lambda d: d.id.map(EXAMPLES))
    tg = pd.read_csv(mc.ML / f"eb_{a.eb_tag}" / f"learn_{a.learn_tag}" / "targets.csv")
    new = tg[tg.pass_plate & ~tg.pass_v1].sort_values("z_mp", ascending=False).head(6)
    both = tg[tg.pass_plate & tg.pass_v1].sort_values("z_bp", ascending=False).head(3)
    ex = pd.concat([ex, stars[stars.id.isin(new.id)].assign(role="eb new with plate model"),
                    stars[stars.id.isin(both.id)].assign(role="eb both")])
    c = stars[(stars.tier == "D") & stars.usable & ~stars.train & (stars.err == "")]
    c = c.sample(400, random_state=SEED)
    rows_c = load_rows(c.sid.values, "v1", a.plate_tag)
    score = []
    for s, g in rows_c.items():
        ref = float(c.loc[c.sid == s, "ref"].iloc[0])
        cov = g.lim.values >= ref + mc.COVER
        f = (~g.det.values) | (g.mag.values > ref + mc.FADE)
        if cov.sum() >= 400:
            score.append((s, cov.sum(), f[cov].mean()))
    score = pd.DataFrame(score, columns=["sid", "n_cov", "faint"]).query("0.15 <= faint <= 0.35")
    pick = score.sort_values("n_cov", ascending=False).head(a.n_controls).sid
    ex = pd.concat([ex, stars[stars.sid.isin(pick)].assign(role="control")])
    rows = load_rows(ex.sid.values, "v1", a.plate_tag)
    out = []
    for s, g in rows.items():
        g = g.copy()
        g["year"] = 1900.0 + (g.jd - mc.JD_1900) / 365.25
        out.append(g)
    r = pd.concat(out, ignore_index=True)
    r = r.merge(ex[["sid", "id"]], on="sid")
    r.to_parquet(od / "examples_rows.parquet", index=False)
    ex.to_csv(od / "examples_stars.csv", index=False)
    md = mc.ML / f"mira_{a.mira_tag}"
    t = pd.read_parquet(md / "tasks.parquet")
    real = t[t.set == "real"].set_index("task")
    cur = {}
    for f in sorted(md.glob("curves_*.npz")):
        z = np.load(f)
        for k in z.files:
            task, era, what = k.split("_")
            sid = real.loc[int(task), "id"] if int(task) in real.index else None
            if sid is not None:
                cur[f"{sid}|{era}|{what}"] = z[k]
    np.savez_compressed(od / "mira_curves.npz", **cur)
    print(ex.role.value_counts().to_string())
    print(f"{len(r):,} rows -> {od}")


if __name__ == "__main__":
    main()
