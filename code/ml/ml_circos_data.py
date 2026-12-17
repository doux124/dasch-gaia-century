import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

CODE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "search"))
from mira_rank_v2 import reliable

HOME = pathlib.Path.home() / "r1-gaia-data"
ML = HOME / "ml"
GD = ML / "gallerydata_v2"

LABELS = {
    "A1": ["SY Cen", "ASAS J103333-4637.1", "RS Cep", "V571 Pup"],
    "A2": ["S Aps", "UW Cen", "GV Oph"],
    "B": ["V391 Cyg", "LX Cyg", "W Dra", "Z Tau"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mira-tag", required=True, help="mira search tag, e.g. v3_2026-12-15")
    ap.add_argument("--mira-names", default=None, help="CSV with gaia_dr4_source_id and name for the Mira passes")
    ap.add_argument("--eb-tag", default="v1")
    ap.add_argument("--fade-tag", default="v1")
    ap.add_argument("--gallery-tag", default="v2", help="ml gallery data folder gallerydata_<tag> (eb_targets.csv, checks.json)")
    a = ap.parse_args()
    global GD
    GD = ML / f"gallerydata_{a.gallery_tag}"
    od = ML / f"circos_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    st = pd.read_parquet(ML / "rows_v1" / "stars.parquet", columns=["id", "ra", "dec", "n_exposures"])
    chk = json.loads((GD / "checks.json").read_text())
    t_bp, t_mp = chk["eb_thr"]["plate"]

    eb = pd.read_csv(GD / "eb_targets.csv")
    eb["score"] = np.maximum(eb.z_bp / t_bp, eb.z_mp / t_mp)
    eb["cls"] = np.where(eb.pass_plate, "pass", np.where(eb.score >= 1, "one_series", "none"))
    eb["sector"] = "A1"

    tk = pd.read_parquet(ML / f"eb_{a.eb_tag}" / "tasks.parquet")
    sc = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ML / f"eb_{a.eb_tag}" / "scan_*.parquet")))])
    nl = tk[(tk["set"] == "test") & (tk["rep"] == 0) & (tk["shape"] == "none")].merge(sc, on="task")
    nl = nl[nl.error.fillna("") == ""]
    p1 = (nl.z_bp >= t_bp) & (nl.ns_bp >= 2)
    p2 = (nl.z_mp >= t_mp) & (nl.ns_mp >= 2)
    nl["score"] = np.maximum(nl.z_bp / t_bp, nl.z_mp / t_mp)
    nl["cls"] = np.where(p1 | p2, "pass", np.where(nl.score >= 1, "one_series", "none"))
    nl["sector"] = "D"

    fd = pd.read_csv(ML / f"fade_{a.fade_tag}" / "targets.csv")
    fv = pd.read_csv(ML / f"fade_{a.fade_tag}" / "fade_vsx.csv")[["id", "keep_bpwin", "vsx_name"]]
    fd = fd.merge(fv, on="id", how="left")
    fd["keep_bpwin"] = fd.keep_bpwin.fillna(False).astype(bool)
    frep = json.loads((ML / f"fade_{a.fade_tag}" / "report.json").read_text())["bp"]
    fscr = json.loads((ML / f"fade_{a.fade_tag}" / "screen_bp.json").read_text())["bp"]
    t_fade = frep["thr_far_1pct_2series"]
    fd["score"] = fd.z_bp / t_fade
    fd["cls"] = np.where(fd.pass_bp & fd.keep_bpwin, "pass", np.where(fd.pass_bp, "screened", "none"))
    fd["sector"] = "A2"
    assert int((fd.cls == "pass").sum()) == fscr["A2_pass_kept_by_screen"], (fd.cls == "pass").sum()
    assert int(fd.pass_bp.sum()) == frep["A2_pass"] == fscr["A2_pass"], fd.pass_bp.sum()
    assert ((fd.score >= 1) | ~fd.pass_bp).all()

    sd = HOME / "dasch" / "search" / f"mira_{a.mira_tag}"
    ms = pd.read_parquet(sd / "stars.parquet")
    r3 = json.loads((sd / "rank_v3.json").read_text())
    cand = pd.read_csv(sd / "candidates_v3.csv")
    for era in ("early", "late"):
        ms[f"rel_{era}"] = reliable(ms, era)
    ms["both"] = ms.rel_early & ms.rel_late
    ms["rate_dd"] = np.log(ms.P_late / ms.P_early) / (ms.Y_late - ms.Y_early)
    base = ms[(ms.error == "") & ms.mira_like & (ms.sat_frac <= 0.5) & (ms.n_series20 >= 2) & (ms.gaia_rel_err < 0.02)
              & ms.both].copy()
    assert len(base) == r3["n_both_reliable"], (len(base), r3["n_both_reliable"])
    base["score"] = (base.rate_dd - r3["pop_median_dd"]).abs() / r3["threshold_abs_rate_dd"]
    passes = set(cand.loc[cand.tier.isin(["A", "B", "C"]), "id"])
    base["cls"] = np.where(base.id.isin(passes), "pass", "none")
    assert int((base.cls == "pass").sum()) == len(passes)
    assert ((base.cls == "pass") == (base.score > 1)).all()
    base["sector"] = "B"

    cols = ["sector", "id", "score", "cls"]
    df = pd.concat([eb[cols], fd[cols], base[cols], nl[cols]], ignore_index=True)
    df = df.merge(st, on="id", how="left")
    assert df.ra.notna().all(), df[df.ra.isna()].head()

    names = {}
    rel = pd.read_csv(HOME / "paper" / "release_v5_2026-12-12" / "eb_century_ephemerides.csv")
    names.update({f"gdr4_{i}": (v if isinstance(v, str) else n) for i, n, v in zip(rel.gaia_dr4_source_id, rel.name, rel.vsx_name)})
    names.update({i: n for i, n in zip(fv.id, fv.vsx_name) if isinstance(n, str)})
    mn = pd.read_csv(a.mira_names) if a.mira_names else pd.read_csv(HOME / "paper" / "release_v5_2026-12-12" / "mira_period_changes.csv")
    names.update({f"gdr4_{i}": n for i, n in zip(mn.gaia_dr4_source_id, mn.name)})
    df["name"] = df.id.map(names).fillna("")
    lab = []
    for sec, want in LABELS.items():
        for w in want:
            hit = df[(df.sector == sec) & (df.name == w)]
            if len(hit) != 1:
                print(f"label {w} ({sec}): {len(hit)} matches, skipped")
                continue
            lab.append(hit.iloc[0][["sector", "id", "ra", "score", "cls", "name"]])
    lab = pd.DataFrame(lab)
    od.mkdir(parents=True)
    df.to_csv(od / "circos.csv", index=False)
    lab.to_csv(od / "labels.csv", index=False)
    summ = {"mira_tag": a.mira_tag, "thr_eb_plate": [t_bp, t_mp], "thr_fade_bp": t_fade,
            "thr_mira": r3["threshold_abs_rate_dd"], "n": df.groupby("sector").size().to_dict(),
            "cls": df.groupby(["sector", "cls"]).size().unstack(fill_value=0).to_dict("index")}
    (od / "summary.json").write_text(json.dumps(summ, indent=1, default=int))
    print(json.dumps(summ, indent=1, default=int))
    print(lab.to_string())


if __name__ == "__main__":
    main()
