import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc
from ml_mira import ERAS, fit_era, model_mag

ML = pathlib.Path.home() / "r1-gaia-data" / "ml"
NAMES = {"gdr4_2134785804823841536": "V391 Cyg", "gdr4_1976303298319464576": "LX Cyg",
         "gdr4_2161655188947776000": "W Dra", "gdr4_1863235466757446528": "V373 Cyg"}


def main():
    from mira_lib import epoch_period
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    gd = ML / f"gallerydata_{a.tag}"
    if (gd / "mira_example_model.csv").exists():
        sys.exit("outputs exist")
    rows = pd.read_parquet(ML / "figdata_v1" / "examples_rows.parquet")
    real = pd.read_csv(gd / "mira_real.csv").set_index("id")
    pts, mod, per = [], [], []
    for gid, name in NAMES.items():
        g = rows[rows.id == gid].sort_values("jd").reset_index(drop=True)
        if g.empty:
            print(name, "no rows")
            continue
        pcol = "p_gaia" if "p_gaia" in real.columns else "p_gaia_x"
        p_gaia = float(real.loc[gid, pcol])
        yr = 1900 + (g.jd.values - mc.JD_1900) / 365.25
        det = g.det.values
        sig = np.where(det, np.maximum((g.q84.values - g.q16.values) / 2, 0.03), 0.1)
        rng = np.random.default_rng(0)
        for lab, lo, hi in ERAS:
            m = (yr >= lo) & (yr < hi)
            md = m & det
            if md.sum() < 40:
                continue
            p_ls = epoch_period(g.jd.values[md], g.mag.values[md].astype(float),
                                np.maximum(g.err.values[md].astype(float), 0.05), p_gaia, rng, n_boot=1)[0]
            r = fit_era(g.jd.values[m], g.mag.values[m], det[m], g.lim.values[m], sig[m], g.p_faint.values[m], 1 / p_ls)
            if r is None:
                continue
            res, (kt, pk) = r
            P = 1 / res["fbar"]
            p_soc = real.loc[gid, f"gp_P_{lab}"]
            print(f"{name} {lab}: P {P:.2f} d (SoC fit {p_soc:.2f}), s_int {res['s_int']:.2f}", flush=True)
            tg = np.linspace(g.jd.values[m].min(), g.jd.values[m].max(), 6000)
            mod.append(pd.DataFrame({"id": gid, "name": name, "era": lab, "year": 1900 + (tg - mc.JD_1900) / 365.25,
                                     "mag": model_mag(res, tg)}))
            per.append(pd.DataFrame({"id": gid, "name": name, "era": lab, "year": 1900 + (kt - mc.JD_1900) / 365.25,
                                     "P": pk, "P_mean": P, "P_mean_soc": p_soc}))
        pts.append(pd.DataFrame({"id": gid, "name": name, "year": yr, "mag": g.mag.values, "lim": g.lim.values,
                                 "det": det, "p_faint": g.p_faint.values, "p_gaia": p_gaia}))
    pd.concat(pts).to_csv(gd / "mira_example_points.csv", index=False)
    pd.concat(mod).to_csv(gd / "mira_example_model.csv", index=False)
    pd.concat(per).to_csv(gd / "mira_example_period.csv", index=False)
    print(f"-> {gd}")


if __name__ == "__main__":
    main()
