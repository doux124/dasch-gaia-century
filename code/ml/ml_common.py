import json
import os
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd

CODE = pathlib.Path(__file__).resolve().parent.parent
for sub in ("clean", "search"):
    if str(CODE / sub) not in sys.path:
        sys.path.insert(0, str(CODE / sub))

HOME = pathlib.Path.home() / "r1-gaia-data"
DATA = HOME / "dasch"
GAIA = HOME / "gaia_dr4"
ML = pathlib.Path(os.environ.get("R1_ML_DIR", HOME / "ml"))
ML_IN = HOME / "ml"
JD_GAIA = 2455197.5
JD_1900 = 2415020.5
COVER, FADE = 0.5, 0.75
TIERS = ("A1", "A2", "B", "D")
TARGET_LISTS = {"A1": "tier_a1_2026-12-02.csv", "A2": "tier_a2_2026-12-02.csv", "B": "tier_b_2026-12-02.csv",
                "D": "tier_d_2026-12-04.csv"}


def paper_thr():
    e = json.loads((DATA / "clean" / "ebinj_v1_2026-12-06" / "report.json").read_text())["either"]
    return {"b": e["thr_b"], "m": e["thr_m"]}


def base_thr(tag="v2"):
    t = json.loads((ML / f"eb_{tag}" / f"learn_{tag}" / "report.json").read_text())["thresholds"]
    return {"b": t["paper"][0], "m": t["paper"][1], "bp": t["plate"][0], "mp": t["plate"][1]}


def is_train(name):
    return zlib.crc32(name.encode()) % 2 == 0


def out_dir(name, tag, exist_ok=False):
    od = ML / f"{name}_{tag}"
    if od.exists() and not exist_ok:
        sys.exit(f"{od} exists; outputs are never overwritten")
    od.mkdir(parents=True, exist_ok=True)
    return od


def star_table():
    parts = []
    for tier, fn in TARGET_LISTS.items():
        t = pd.read_csv(DATA / "targets" / fn, usecols=["id", "ra", "dec"])
        t["tier"] = tier
        parts.append(t)
    st = pd.concat(parts, ignore_index=True).drop_duplicates("id")

    a1 = pd.read_parquet(GAIA / "tier_a1_2026-12-02.parquet")
    a1["id"] = "gdr4_" + a1.SOURCE_ID.astype(str)
    a1 = a1.rename(columns={"phot_g_mean_mag": "G", "phot_bp_mean_mag": "BP", "phot_rp_mean_mag": "RP",
                            "derived_primary_ecl_depth": "ecl_depth", "derived_primary_ecl_duration": "ecl_dur"})
    a1["period"] = 1.0 / a1.frequency
    gs = [a1[["id", "G", "BP", "RP", "period", "ecl_depth", "ecl_dur", "ruwe"]]]
    for fn in ("tier_a2_pos_2026-12-02.parquet", "tier_b_pos_2026-12-02.parquet"):
        p = pd.read_parquet(GAIA / fn)
        p["id"] = "gdr4_" + p.source_id.astype(str)
        gs.append(p.rename(columns={"phot_g_mean_mag": "G", "phot_bp_mean_mag": "BP",
                                    "phot_rp_mean_mag": "RP"})[["id", "G", "BP", "RP", "ruwe"]])
    c = pd.read_parquet(ML_IN / "controls_gaia_v1_2026-12-15.parquet")
    gs.append(c.rename(columns={"phot_g_mean_mag": "G", "phot_bp_mean_mag": "BP"}).assign(
        RP=lambda x: x.BP - x.bp_rp)[["id", "G", "BP", "RP", "ruwe"]])
    g = pd.concat(gs, ignore_index=True).drop_duplicates("id")
    st = st.merge(g, on="id", how="left")
    st["bp_rp"] = st.BP - st.RP

    b = pd.read_parquet(GAIA / "tier_b_sel_2026-12-02.parquet")
    b["id"] = "gdr4_" + b.source_id.astype(str)
    st = st.merge(b[["id", "period_main_d", "amp_g_main"]], on="id", how="left")
    st["period"] = st.period.fillna(st.pop("period_main_d"))
    a2 = pd.read_parquet(GAIA / "tier_a2_sel_2026-12-02.parquet")
    a2["id"] = "gdr4_" + a2.source_id.astype(str)
    st = st.merge(a2[["id", "depth_g"]], on="id", how="left")

    s = pd.concat([pd.read_parquet(DATA / "clean" / "summary_v1_2026-12-04.parquet"),
                   pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")]).drop_duplicates("id")
    s = s[["id", "n_exposures", "n_det", "n_det_good", "n_ul", "n_ul_inform", "apass_b", "rms_mag", "year_min",
           "year_max", "n_decades5", "error"]]
    st = st.merge(s, on="id", how="left")
    st["has_plates"] = st.n_exposures.notna() & (st.error.fillna("") == "")
    st["usable"] = st.has_plates & (st.n_det_good >= 50) & (st.n_decades5 >= 4)
    st["train"] = st.id.map(is_train)
    return st.reset_index(drop=True)


def gal_b(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    ra_gp, dec_gp = np.radians(192.85948), np.radians(27.12825)
    sb = np.sin(dec) * np.sin(dec_gp) + np.cos(dec) * np.cos(dec_gp) * np.cos(ra - ra_gp)
    return np.degrees(np.arcsin(np.clip(sb, -1, 1)))
