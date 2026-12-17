import argparse
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clean"))
sys.path.insert(0, str(HERE))
from injection import load_control
from eb_period_check import gaia_index, load_gaia

HOME = pathlib.Path.home() / "r1-gaia-data"
P = HOME / "paper"
JD_GAIA = 2455197.5
COVER = 0.5
EB_EXAMPLES = {"gdr4_556832549897897984": "RS Cep", "gdr4_6080199284709111808": "HD 112996A",
               "gdr4_2225679029482129280": "TYC 4481-358-1"}
MIRA_EXAMPLES = ["V391 Cyg", "V373 Cyg", "VV Aur", "FG Ori", "LX Cyg", "W Dra"]
SERIES = ("md", "ac", "ax")
GAIA_EPOCH = 2017.4


def missed(od):
    zp = HOME / "dasch" / "clean" / "zp_v1_2026-12-05"
    st = pd.read_parquet(zp / "stars.parquet", columns=["sid", "ref"])
    rows = pd.read_parquet(zp / "rows.parquet", columns=["sid", "series", "det", "use", "lim"])
    rows = rows[rows.use & np.isfinite(rows.lim)]
    rows = rows.merge(st, on="sid", how="left")
    rows["margin"] = rows.lim - rows.ref
    edges = np.arange(-0.5, 3.01, 0.25)
    rows["bin"] = pd.cut(rows.margin, edges)
    out = []
    for name, d in [("all", rows)] + [(s, rows[rows.series.astype(str) == s]) for s in SERIES]:
        g = d.groupby("bin", observed=True).agg(n=("det", "size"), n_missed=("det", lambda v: int((~v).sum())))
        g = g.reset_index()
        g["margin_mid"] = [b.mid for b in g["bin"]]
        g["series"] = name
        out.append(g[["series", "margin_mid", "n", "n_missed"]])
    m = pd.concat(out)
    m["rate"] = m.n_missed / m.n
    m.to_csv(od / "fig1_missed.csv", index=False)


def folds(od, cat):
    idx = gaia_index()
    rows = []
    for sid, name in EB_EXAMPLES.items():
        r = cat[cat.id == sid].iloc[0]
        c, ref = load_control(sid)
        u = c[c.use]
        t = u.jd.values
        x = (t - r.Tmin_bjd) / r.P_cent
        dt = (x - np.rint(x)) * r.P_cent
        win = 3 * r.dur * r.P_cent
        keep = np.abs(dt) < win
        det = u.det.values
        lim_ok = u.lim.values >= ref + COVER
        for k in np.where(keep & (det | lim_ok))[0]:
            rows.append({"star": name, "src": "DASCH plates", "dt_d": dt[k], "year": u.year.values[k],
                         "dmag": (u.mag.values[k] if det[k] else u.lim.values[k]) - ref, "upper": not det[k],
                         "P": r.P_cent, "dur_d": r.dur * r.P_cent})
        g = load_gaia(idx, int(sid[5:]))
        if g is not None and len(g):
            tg = g.g_obs_time.values + JD_GAIA
            xg = (tg - r.Tmin_bjd) / r.P_cent
            dtg = (xg - np.rint(xg)) * r.P_cent
            base = np.median(g.g_mag.values[np.abs(dtg) > win])
            for k in np.where(np.abs(dtg) < win)[0]:
                rows.append({"star": name, "src": "Gaia DR4", "dt_d": dtg[k], "year": 2010.0 + g.g_obs_time.values[k] / 365.25,
                             "dmag": g.g_mag.values[k] - base, "upper": False, "P": r.P_cent,
                             "dur_d": r.dur * r.P_cent})
    pd.DataFrame(rows).to_csv(od / "fig2_folds.csv", index=False)


def mira(od, mira_tag, mira_table):
    m = HOME / "dasch" / "search" / f"mira_{mira_tag}"
    c = pd.read_csv(m / "candidates_v3.csv")
    z = pd.read_csv(m / "triage_ztf.csv")[["id", "P_ztf", "Y_ztf", "n_ztf"]]
    names = pd.read_csv(P / mira_table / "mira_period_changes.csv")[["gaia_dr4_source_id", "name"]]
    names["id"] = "gdr4_" + names.gaia_dr4_source_id.astype(str)
    bl = pd.read_parquet(m / "blocks.parquet")
    c = c.merge(z, on="id", how="left").merge(names[["id", "name"]], on="id", how="left")
    rows = []
    for nm in MIRA_EXAMPLES:
        if not (c.name == nm).any():
            print(f"WARNING: {nm} is not among the passes of mira_{mira_tag}")
            continue
        r = c[c.name == nm].iloc[0]
        lab = f"{r['name']}"
        for b in bl[(bl.id == r.id) & (bl.kind == "indep")].itertuples():
            rows.append({"star": lab, "src": "Plates, 20-yr block", "year": b.mid_year, "P": b.period, "err": np.nan})
        rows.append({"star": lab, "src": "Plates, era", "year": r.Y_early, "P": r.P_early, "err": r.boot_early})
        rows.append({"star": lab, "src": "Plates, era", "year": r.Y_late, "P": r.P_late, "err": r.boot_late})
        rows.append({"star": lab, "src": "Gaia DR4", "year": GAIA_EPOCH, "P": r.p_gaia, "err": r.p_gaia * r.gaia_rel_err})
        if r.n_ztf > 0 and np.isfinite(r.P_ztf):
            rows.append({"star": lab, "src": "ZTF", "year": r.Y_ztf, "P": r.P_ztf, "err": np.nan})
    d = pd.DataFrame(rows)
    d["order"] = d.star.map({n: i for i, n in enumerate(dict.fromkeys(d.star))})
    d.to_csv(od / "fig3_mira.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mira-tag", default="v2_2026-12-06", help="Mira search folder mira_<tag>")
    ap.add_argument("--mira-table", default="mira_table_v3_2026-12-12", help="mira_table.py output folder (names)")
    a = ap.parse_args()
    od = P / f"figdata_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    od.mkdir(parents=True)
    shutil.copy(P / "usable_by_bmag_v1_2026-12-11.csv", od / "fig1_usable.csv")
    cat = pd.read_parquet(P / "eb_catalogue_v3_2026-12-11" / "catalogue.parquet")
    cc = cat[cat.P_cent.notna()]
    cc[["id", "main_id", "P_cent", "rel_err_cent", "rel_err_gaia", "eras_used"]].to_csv(od / "fig2_precision.csv",
                                                                                         index=False)
    folds(od, cat)
    mira(od, a.mira_tag, a.mira_table)
    tr = pd.read_parquet(HOME / "dasch" / "clean" / "inject_v1_2026-12-05" / "trend.parquet")
    tr[np.isfinite(tr.slope_mag_per_century)].to_csv(od / "fig4_slopes.csv", index=False)
    missed(od)
    for f in sorted(od.iterdir()):
        print(f.name, sum(1 for _ in open(f)) - 1, "rows")


if __name__ == "__main__":
    main()
