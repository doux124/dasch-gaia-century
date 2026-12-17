import argparse
import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd
from astropy.table import Column, MaskedColumn, Table

CODE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "search"))
from mira_rank_v2 import reliable, rsd

HOME = pathlib.Path.home() / "r1-gaia-data"
P, ML = HOME / "paper", HOME / "ml"
MIRA_SEARCH = HOME / "dasch" / "search" / "mira_v3_2026-12-15"
TITLE = ("A Learned Error Model for the Harvard Plates: Century Ephemerides and Calibrated Searches of Gaia DR4 "
         "Variable Stars")
AUTHORS = "Low, J. J. Y."
MODEL_FILES = ["model_miss.txt", "model_miss_plateonly.txt", "model_q16.txt", "model_q50.txt", "model_q84.txt",
               "report.json", "eval_calibration.csv", "leak_check.csv", "leak_check_summary.json", "rmax.json",
               "expo_meta.json"]

EB = {
    "gaia_dr4_source_id": ("", "Gaia DR4 source identifier"),
    "name": ("", "Common name (SIMBAD or VSX), if any"),
    "ra_deg": ("deg", "Right ascension (ICRS, Gaia DR4)"),
    "dec_deg": ("deg", "Declination (ICRS, Gaia DR4)"),
    "g_mag": ("mag", "Gaia median G magnitude"),
    "gaia_depth_mag": ("mag", "Depth of the primary eclipse in the Gaia DR4 two-Gaussian model"),
    "eclipse_width_phase": ("", "Width of the primary eclipse in phase (Gaia DR4 model)"),
    "p_gaia_d": ("d", "Gaia DR4 period"),
    "p_gaia_err_d": ("d", "Error of the Gaia DR4 period"),
    "p_century_d": ("d", "Century period from the eclipse times by era"),
    "p_century_err_d": ("d", "Error of the century period, formal error times 2.36"),
    "p_century_err_formal_d": ("d", "Formal error of the century period"),
    "tmin_hjd_bjd": ("d", "Time of primary minimum near the weighted mean epoch (plates HJD, Gaia BJD(TCB))"),
    "tmin_err_d": ("d", "Error of tmin, formal error times 2.36"),
    "eras": ("", "Eras timed: A <1925, B 1925-1953, C >=1968 (plates), G Gaia DR4"),
    "year_first": ("yr", "Mean epoch of the first era timed"),
    "year_last": ("yr", "Mean epoch of the last era timed"),
    "z_p": ("", "(P_century - P_Gaia) / hypot(p_century_err_d, p_gaia_err_d), with the scaled century error"),
    "dchi2_bend": ("", "Chi-squared of a line minus that of a parabola through the era times"),
    "plate_score": ("", "Plate score that passed: b (faint-plate share) or m (mean offset)"),
    "simbad_main_id": ("", "SIMBAD main identifier"),
    "simbad_otype": ("", "SIMBAD object type"),
    "known_variable_outside_gaia": ("", "1 if listed as variable outside Gaia (SIMBAD or VSX)"),
    "p_published_d": ("d", "Published non-Gaia period from SIMBAD, if any"),
    "p_published_ref": ("", "Bibcode of the published period"),
    "period_verdict": ("", "Period check of Appendix C (agree, G2, G3, G1/2, GX, L, L/2, U)"),
    "equal_eclipses_gaia_model": ("", "1 if the Gaia model has two eclipses of nearly equal depth"),
    "vsx_name": ("", "VSX name within 10 arcsec"),
    "vsx_type": ("", "VSX variability type"),
    "vsx_period_d": ("d", "VSX period"),
    "vsx_sep_arcsec": ("arcsec", "Separation of the VSX match"),
}
PO = {
    "gaia_dr4_source_id": EB["gaia_dr4_source_id"],
    "ra_deg": EB["ra_deg"], "dec_deg": EB["dec_deg"], "g_mag": EB["g_mag"],
    "p_gaia_d": ("d", "Gaia DR4 period (search ephemeris)"),
    "eclipse_width_phase": EB["eclipse_width_phase"], "gaia_depth_mag": EB["gaia_depth_mag"],
    "n_exposures": ("", "Plate exposures used"),
    "n_detections": ("", "Plate detections used"),
    "z_faint_fixed": ("", "Faint-plate score with one rate per star (z_b)"),
    "z_offset_fixed": ("", "Mean-offset score with one scatter per star (z_m)"),
    "z_faint_plate_model": ("", "Faint-plate score with the plate model (z_bp)"),
    "z_offset_plate_model": ("", "Mean-offset score with the plate model (z_mp)"),
    "pass_fixed_rates": ("", "1 if a fixed-rate score passes at thresholds set on the controls"),
    "pass_plate_model": ("", "1 if a plate-model score passes at thresholds set on the controls"),
    "pass_fixed_rates_tc": ("", "1 if a fixed-rate score passes at the target-calibrated thresholds"),
    "pass_plate_model_tc": ("", "1 if a plate-model score passes at the target-calibrated thresholds"),
    "plate_score": ("", "Plate-model score used for timing: bp (faint plates) or mp (offset)"),
    "p_century_d": ("d", "Century period from plate-model era timing"),
    "p_century_err_d": EB["p_century_err_d"], "p_century_err_formal_d": EB["p_century_err_formal_d"],
    "tmin_hjd_bjd": EB["tmin_hjd_bjd"], "tmin_err_d": EB["tmin_err_d"], "eras": EB["eras"],
    "z_p": EB["z_p"],
}
FADE = {
    "gaia_dr4_source_id": EB["gaia_dr4_source_id"],
    "ra_deg": EB["ra_deg"], "dec_deg": EB["dec_deg"], "g_mag": EB["g_mag"],
    "bp_rp_mag": ("mag", "Gaia BP-RP colour"),
    "gaia_dip_depth_mag": ("mag", "Faintest Gaia G point below the median"),
    "z_fixed": ("", "Fade score with fixed rates"),
    "centre_year_fixed": ("yr", "Centre of the fixed-rate fade window"),
    "width_yr_fixed": ("yr", "Width of the fixed-rate fade window"),
    "pass_fixed_rates": ("", "1 if the fixed-rate fade search passes"),
    "screen_kept_fixed": ("", "1 if the same-night screen keeps the fixed-rate window"),
    "z_plate_model": ("", "Fade score with the plate model (z_bp)"),
    "centre_year_plate_model": ("yr", "Centre of the plate-model fade window"),
    "width_yr_plate_model": ("yr", "Width of the plate-model fade window"),
    "n_plates_inside_plate_model": ("", "Covered plates inside the plate-model window"),
    "n_series_plate_model": ("", "Plate series agreeing inside the plate-model window"),
    "pass_plate_model": ("", "1 if the plate-model fade search passes"),
    "screen_contradicted_share": ("", "Share of faint plates in the window contradicted by a same-night detection"),
    "screen_faint_detection_share": ("", "Share of faint plates in the window that are faint detections"),
    "screen_kept_plate_model": ("", "1 if the same-night screen keeps the plate-model window"),
    "vsx_name": EB["vsx_name"], "vsx_type": EB["vsx_type"], "vsx_period_d": EB["vsx_period_d"],
    "vsx_sep_arcsec": EB["vsx_sep_arcsec"],
}
MIRA_EXTRA = {
    "z_gaia": ("", "Step from the late era to Gaia in robust standard deviations, signed by the plate change"),
    "ztf_alias": ("", "1 if the ZTF period lies more than 10% from the Gaia period (an alias)"),
    "gcvs_name": ("", "GCVS name within 15 arcsec"),
    "gcvs_type": ("", "GCVS variability type"),
    "gcvs_period_d": ("d", "GCVS period"),
    "gcvs_epoch_jd": ("d", "GCVS epoch of maximum (JD)"),
    "gcvs_period_ref": ("", "GCVS reference of the period (first line)"),
}
MIRA_UNITS = {"ra_deg": "deg", "dec_deg": "deg", "g_mag": "mag", "gaia_g_half_amplitude_mag": "mag",
              "p_early_d": "d", "p_early_err_d": "d", "year_early": "yr", "p_late_d": "d", "p_late_err_d": "d",
              "year_late": "yr", "p_gaia_d": "d", "p_gaia_err_d": "d", "p_ztf_d": "d", "year_ztf": "yr",
              "dlnp_dt_plates_per_yr": "yr-1", "dlnp_dt_late_to_gaia_per_yr": "yr-1", "plate_amplitude_mag": "mag",
              "gcvs_period_d": "d", "gcvs_epoch_jd": "d"}
MIRA_DESC = {
    "rank": "Rank by significance of the plate-era change", "rank_6dec": "Rank in the 6 Dec list, if any",
    "tier": "A: Gaia continues the change, B: opposite side within threshold, C: opposite side beyond",
    "gaia_dr4_source_id": "Gaia DR4 source identifier", "name": "Common name", "ra_deg": "Right ascension (ICRS)",
    "dec_deg": "Declination (ICRS)", "g_mag": "Gaia mean G magnitude",
    "gaia_g_half_amplitude_mag": "Gaia G half-amplitude of the main term", "chemical_type": "Gaia chemical type",
    "p_early_d": "Plate period before 1953", "p_early_err_d": "Bootstrap error of p_early",
    "year_early": "Mean epoch of the early era", "p_late_d": "Plate period from 1968 on",
    "p_late_err_d": "Bootstrap error of p_late", "year_late": "Mean epoch of the late era",
    "p_gaia_d": "Gaia DR4 period", "p_gaia_err_d": "Error of the Gaia DR4 period", "p_ztf_d": "ZTF DR24 period",
    "year_ztf": "Mean epoch of the ZTF photometry", "dlnp_dt_plates_per_yr": "Rate of change of ln P between eras",
    "dlnp_dt_late_to_gaia_per_yr": "Rate of change of ln P from the late era to Gaia",
    "block_periods_year_d": "Periods of independent 20-yr blocks, as year:period;...",
    "plate_series_robust": "1 if the change survives dropping each major plate series",
    "plate_amplitude_mag": "Plate amplitude", "hand_grade": "Grade by eye (Tier A): strong, moderate, weak, alias, known",
    "literature": "K published change, O opposite published change, N none found",
    "literature_note": "Literature note", "simbad_main_id": "SIMBAD main identifier",
    "simbad_otype": "SIMBAD object type", "simbad_periods_d": "SIMBAD periods, ;-separated",
    "simbad_period_refs": "Bibcodes of the SIMBAD periods", "simbad_n_refs": "Number of SIMBAD references",
    "simbad_period_change_refs": "SIMBAD references whose titles mention a period change",
}


README = """# Data release for "{title}"

{authors} Release {tag}, built by `code/paper/release_v7.py`.

Each table is given as CSV and as an AAS machine-readable table (`*_mrt.txt`) with the same columns. Flags are 0/1 in
the MRT files and True/False in the CSV files. Missing values are empty.

## Files

| File | Rows | Content |
|---|---|---|
| `eb_century_ephemerides` | {n_eb} | The eclipsing binaries detected by the first (fixed-rate) eclipse search, with century ephemerides for the 370 timed in at least two eras (Table 3 of the paper in full) |
| `eb_plate_model_only` | {n_po} | Binaries detected only with the plate model at thresholds set on the control stars, with flags at the target-calibrated thresholds and century ephemerides for the eight that could be timed with the plate-model scores (Appendix A) |
| `single_fades` | {n_fade} | Single-dip candidates that pass the fixed-rate or the plate-model fade search |
| `mira_period_changes` | {n_mira} | Mira-like variables whose period changed between the plate eras (before 1953 and from 1968 on) |
| `plate_model/` | | The trained plate model (LightGBM text models) and its evaluation files{preds} |
| `release_info.json` | | Row counts and the constants of the z_G scale |
| `SHA256SUMS.txt` | | Checksums of every file |

Times of minimum mix DASCH HJD (plates) and Gaia BJD(TCB), which differ by at most about 2 minutes. Century-period and
minimum-time errors are the formal errors multiplied by 2.36, the factor that matched them to the minimum timings of
Kreiner (2004) for 30 binaries; the formal period errors are also given.

## Plate model

- `model_miss.txt`: probability that a constant star is missed, or more than 0.75 mag fainter than its reference
  magnitude, at an exposure that covers it (limit at least 0.5 mag fainter than the reference).
- `model_q16.txt`, `model_q50.txt`, `model_q84.txt`: quantiles of (magnitude - reference) of a detection.
- `model_miss_plateonly.txt`: the ablation without star-level features.
- `report.json`, `eval_calibration.csv`: held-out evaluation on the test-half controls. `leak_check*`: the leakage
  check. `rmax.json`, `expo_meta.json`: constants used by the features.
- Features are built by `code/ml/ml_plate.py` (class `Feats`) from DASCH DR7 light curves cleaned by
  `code/clean/dasch_clean.py`.{preds_text}

## Columns

{columns}
"""


def readme(od, tag, n, specs, preds):
    cols = []
    for stem, spec in specs.items():
        cols.append(f"### {stem}\n\n| Column | Unit | Description |\n|---|---|---|")
        cols += [f"| {c} | {u} | {d} |" for c, (u, d) in spec.items()]
        cols.append("")
    pt = ("\n- `pred_keyed_*.parquet` (eight chunks, 29,444,807 rows): the model's predictions for every kept exposure "
          "of every searched star, with `pred_keyed_summary.json` giving the rows and stars per chunk. Columns: "
          "`gaia_dr4_source_id`; `jd` (HJD of the exposure, from DASCH); `series`, `plate` and `exp` (the DASCH plate "
          "series, plate number and exposure number on the plate); `det` (the star was detected); `p_faint` (the "
          "probability that a constant star at this exposure is missed or more than 0.75 mag faint); `q16`, `q50`, "
          "`q84` (predicted quantiles of mag - ref for a detection, in mag, empty for upper limits); `test_half` (the "
          "star is a test-half control); `train_half` (a training-half control, whose predictions are out-of-fold).")
    (od / "README.md").write_text(README.format(
        title=TITLE, authors=AUTHORS, tag=tag, n_eb=n["eb_century_ephemerides"], n_po=n["eb_plate_model_only"],
        n_fade=n["single_fades"], n_mira=n["mira_period_changes"],
        preds=", and its predictions for every kept exposure of the searched stars" if preds else "",
        preds_text=pt if preds else "", columns="\n".join(cols)))


def as_table(df, spec):
    t = Table()
    for c in df.columns:
        unit, desc = spec[c]
        v = df[c]
        if v.dtype == bool:
            v = v.astype(int)
        elif v.dtype == object and v.notna().any() and set(v.dropna().unique()) <= {True, False}:
            v = v.map({True: 1, False: 0}).astype("Int64")
        if str(v.dtype) == "Int64":
            col = (MaskedColumn(v.fillna(0).astype(np.int64).values, name=c, mask=v.isna().values) if v.isna().any()
                   else Column(v.astype(np.int64).values, name=c))
        elif v.dtype.kind == "f":
            x = v.values.astype(np.float64)
            col = MaskedColumn(x, name=c, mask=~np.isfinite(x)) if not np.isfinite(x).all() else Column(x, name=c)
        elif v.dtype.kind in "iu":
            col = Column(v.values, name=c)
        else:
            s = np.asarray(v.astype(object).where(v.notna(), "").astype(str).tolist(), dtype=str)
            col = MaskedColumn(s, name=c, mask=(s == "")) if (s == "").any() else Column(s, name=c)
        col.unit = unit or None
        col.description = desc
        t.add_column(col)
    return t


def write(df, spec, od, stem, caption):
    missing = [c for c in df.columns if c not in spec]
    assert not missing, f"{stem}: no description for {missing}"
    df.to_csv(od / f"{stem}.csv", index=False)
    t = as_table(df, spec)
    t.write(od / f"{stem}_mrt.txt", format="ascii.mrt")
    txt = (od / f"{stem}_mrt.txt").read_text()
    txt = txt.replace("Title:", f"Title: {TITLE}", 1).replace("Authors:", f"Authors: {AUTHORS}", 1)
    txt = txt.replace("Table:", f"Table: {caption}", 1)
    (od / f"{stem}_mrt.txt").write_text(txt)
    back = Table.read(od / f"{stem}_mrt.txt", format="ascii.mrt")
    assert len(back) == len(df) and back.colnames == list(df.columns), f"{stem}: MRT round trip"
    return len(df)


def mira(a):
    mi = pd.read_csv(P / "mira_table_v4_2026-12-15" / "mira_period_changes.csv")
    c = pd.read_csv(MIRA_SEARCH / "candidates_v3.csv")
    c = c[c.tier.isin(["A", "B", "C"])].copy()
    st = pd.read_parquet(MIRA_SEARCH / "stars.parquet")
    b = st[(st.error == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2) & (st.gaia_rel_err < 0.02)]
    b = b[reliable(b, "early") & reliable(b, "late")]
    non = np.log(b.p_gaia / b.P_late)[~b.id.isin(set(c.id))]
    g_med, g_sd = float(non.median()), float(rsd(non))
    c["z_gaia"] = np.sign(c.rate_dd) * (np.log(c.p_gaia / c.P_late) - g_med) / g_sd
    c["gaia_dr4_source_id"] = c.id.str.replace("gdr4_", "", regex=False).astype(np.int64)
    assert len(c) == len(mi) == 83 and set(c.gaia_dr4_source_id) == set(mi.gaia_dr4_source_id)
    m = mi.merge(c[["gaia_dr4_source_id", "z_gaia", "p_gaia", "P_late"]], on="gaia_dr4_source_id")
    assert np.allclose(m.p_gaia.round(2), m.p_gaia_d) and np.allclose(m.P_late.round(2), m.p_late_d)
    m["z_gaia"] = m.z_gaia.round(2)
    m = m.drop(columns=["p_gaia", "P_late"])
    for fz in sorted(MIRA_SEARCH.glob("triage_ztf_refetch_*.csv")):
        rf = pd.read_csv(fz)
        rf = rf[rf.n_ztf > 0].assign(gaia_dr4_source_id=lambda x: x.id.str.replace("gdr4_", "", regex=False).astype(np.int64))
        i = m.gaia_dr4_source_id.isin(rf.gaia_dr4_source_id)
        assert m.loc[i, "p_ztf_d"].isna().all()
        zr = rf.set_index("gaia_dr4_source_id")
        m.loc[i, "p_ztf_d"] = m.loc[i, "gaia_dr4_source_id"].map(zr.P_ztf).round(1).values
        m.loc[i, "year_ztf"] = m.loc[i, "gaia_dr4_source_id"].map(zr.Y_ztf).round(1).values
    assert int(m.p_ztf_d.notna().sum()) == 41
    m["ztf_alias"] = (np.abs(np.log(m.p_ztf_d / m.p_gaia_d)) > 0.1).where(m.p_ztf_d.notna())
    g = pd.read_csv(P / "gcvs_mira_v3local_2026-12-15" / "gcvs_mira.csv")
    refs = {}
    for ln in open(HOME / "reference" / "gcvs" / "refs.dat", encoding="latin-1"):
        refs.setdefault(ln[:5], ln[7:].strip())
    g["gcvs_period_ref"] = g.gcvs_refs.astype(str).str.split().str[0].map(lambda r: refs.get(r, ""))
    gk = g[["gaia_dr4_source_id", "gcvs_name", "gcvs_type", "gcvs_period_d", "gcvs_epoch_jd", "gcvs_period_ref"]]
    n = len(m)
    m = m.merge(gk, on="gaia_dr4_source_id", how="left")
    assert len(m) == n
    cols = list(mi.columns)
    cols.insert(cols.index("dlnp_dt_plates_per_yr") + 1, "z_gaia")
    cols.insert(cols.index("year_ztf") + 1, "ztf_alias")
    m = m[cols + [x for x in gk.columns if x != "gaia_dr4_source_id"]]
    spec = {k: (MIRA_UNITS.get(k, ""), MIRA_DESC[k]) for k in mi.columns}
    spec.update(MIRA_EXTRA)
    return m, spec, {"z_gaia_median": g_med, "z_gaia_sd": g_sd, "n_nonpassing": int(len(non))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timing", default="v1")
    ap.add_argument("--pred-keys", default="")
    ap.add_argument("--skip-preds", action="store_true")
    a = ap.parse_args()
    od = P / f"release_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; use a new tag")
    if not a.pred_keys and not a.skip_preds:
        sys.exit("give --pred-keys (from code/ml/ml_pred_keys.py on SoC) or --skip-preds")
    pk = pathlib.Path(a.pred_keys).expanduser() if a.pred_keys else None
    if pk and not (pk / "summary.json").exists():
        sys.exit(f"{pk}/summary.json missing")
    info = {}

    eb = pd.read_csv(P / "release_v7a_2026-12-15" / "eb_century_ephemerides.csv")
    assert len(eb) == 397 and int(np.isfinite(eb.p_century_d).sum()) == 370
    vsx = pd.read_csv(P / "vsx_v1_2026-12-12" / "vsx.csv")
    eb = eb.merge(vsx[["gaia_dr4_source_id", "vsx_name", "vsx_type", "vsx_period_d", "vsx_sep_arcsec"]],
                  on="gaia_dr4_source_id", how="left")
    assert len(eb) == 397
    eb["z_p"] = ((eb.p_century_d - eb.p_gaia_d) / np.hypot(eb.p_century_err_d, eb.p_gaia_err_d)).round(2)
    assert int((eb.z_p.abs() > 3).sum()) == 17 and int(np.isfinite(eb.z_p).sum()) == 370
    for c in ("p_gaia_d", "p_century_d", "tmin_hjd_bjd", "tmin_err_d"):
        eb[c] = eb[c].round(6)
    for c in ("p_gaia_err_d", "p_century_err_d", "p_century_err_formal_d"):
        eb[c] = eb[c].map(lambda x: float(f"{x:.3g}") if np.isfinite(x) else np.nan)

    t = pd.read_csv(ML / "gallerydata_v5" / "eb_targets.csv")
    fl = pd.read_csv(ML / "eb_v2" / "masknull_v1" / "targets_tc_v1.csv")
    t = t.drop(columns=["pass_paper_tc", "pass_plate_tc"]).merge(fl[["id", "pass_paper_tc", "pass_plate_tc"]],
                                                                 on="id")
    po = t[t.pass_plate & ~t.pass_v1].copy()
    assert len(po) == 93 and int(po.pass_plate_tc.sum()) == 21
    a1 = pd.read_parquet(HOME / "gaia_dr4" / "tier_a1_2026-12-02.parquet",
                         columns=["SOURCE_ID", "ra", "dec", "g_median"])
    a1["id"] = "gdr4_" + a1.SOURCE_ID.astype(str)
    po = po.merge(a1[["id", "ra", "dec", "g_median"]], on="id", how="left")
    tm = pd.read_csv(ML / "eb_v2" / f"timing_{a.timing}" / "stars.csv")
    tm = tm[tm.id.isin(po.id)]
    po = po.merge(tm[["id", "kind", "P_cent", "P_cent_err", "P_cent_err_formal", "Tmin_bjd", "Tmin_err",
                      "eras_used", "z_P"]], on="id", how="left")
    timed = np.isfinite(po.P_cent)
    assert int(timed.sum()) == 8 and po.pass_plate_tc[timed].all()
    po.loc[~timed, "eras_used"] = np.nan
    po.insert(0, "gaia_dr4_source_id", po.id.str.replace("gdr4_", "", regex=False).astype(np.int64))
    po = po.rename(columns={
        "ra": "ra_deg", "dec": "dec_deg", "g_median": "g_mag", "P0": "p_gaia_d", "dur": "eclipse_width_phase",
        "depth_gaia": "gaia_depth_mag", "n_rows": "n_exposures", "n_det": "n_detections", "z_b": "z_faint_fixed",
        "z_m": "z_offset_fixed", "z_bp": "z_faint_plate_model", "z_mp": "z_offset_plate_model",
        "pass_paper": "pass_fixed_rates", "pass_plate": "pass_plate_model", "pass_paper_tc": "pass_fixed_rates_tc",
        "pass_plate_tc": "pass_plate_model_tc", "kind": "plate_score", "P_cent": "p_century_d",
        "P_cent_err": "p_century_err_d", "P_cent_err_formal": "p_century_err_formal_d", "Tmin_bjd": "tmin_hjd_bjd",
        "Tmin_err": "tmin_err_d", "eras_used": "eras", "z_P": "z_p"})
    po = po[list(PO)].sort_values("ra_deg").reset_index(drop=True)
    po = po.astype({c: np.float64 for c in po.columns if po[c].dtype == np.float32})
    for c, nd in (("ra_deg", 6), ("dec_deg", 6), ("g_mag", 3), ("p_gaia_d", 6), ("eclipse_width_phase", 4),
                  ("gaia_depth_mag", 3), ("z_faint_fixed", 2), ("z_offset_fixed", 2), ("z_faint_plate_model", 2),
                  ("z_offset_plate_model", 2), ("p_century_d", 6), ("tmin_hjd_bjd", 6), ("tmin_err_d", 6),
                  ("z_p", 2)):
        po[c] = po[c].round(nd)
    for c in ("p_century_err_d", "p_century_err_formal_d"):
        po[c] = po[c].map(lambda x: float(f"{x:.2g}") if np.isfinite(x) else np.nan)

    f = pd.read_csv(ML / "fade_v2" / "fade_vsx.csv")
    assert len(f) == 64 and f.pass_paper.sum() == 33 and f.pass_bp.sum() == 40
    assert int((f.pass_paper & f.screen_keep).sum()) == 6 and int((f.pass_bp & f.keep_bpwin).sum()) == 15
    f.insert(0, "gaia_dr4_source_id", f.id.str.replace("gdr4_", "", regex=False).astype(np.int64))
    f = f.rename(columns={
        "ra": "ra_deg", "dec": "dec_deg", "G": "g_mag", "bp_rp": "bp_rp_mag", "depth_g": "gaia_dip_depth_mag",
        "z_paper": "z_fixed", "cen_paper": "centre_year_fixed", "dur_paper": "width_yr_fixed",
        "pass_paper": "pass_fixed_rates", "screen_keep": "screen_kept_fixed", "z_bp": "z_plate_model",
        "cen_bp": "centre_year_plate_model", "dur_bp": "width_yr_plate_model",
        "nin_bp": "n_plates_inside_plate_model", "ns_bp": "n_series_plate_model", "pass_bp": "pass_plate_model",
        "contra_bpwin": "screen_contradicted_share", "faint_det_bpwin": "screen_faint_detection_share",
        "keep_bpwin": "screen_kept_plate_model", "vsx_period": "vsx_period_d", "vsx_sep": "vsx_sep_arcsec"})
    f = f[list(FADE)].sort_values("ra_deg").reset_index(drop=True)
    f = f.astype({c: np.float64 for c in f.columns if f[c].dtype == np.float32})
    for c, nd in (("ra_deg", 6), ("dec_deg", 6), ("g_mag", 3), ("bp_rp_mag", 3), ("gaia_dip_depth_mag", 3),
                  ("z_fixed", 2), ("centre_year_fixed", 1), ("width_yr_fixed", 1), ("z_plate_model", 2),
                  ("centre_year_plate_model", 1), ("width_yr_plate_model", 1), ("screen_contradicted_share", 3),
                  ("screen_faint_detection_share", 3), ("vsx_sep_arcsec", 2)):
        f[c] = f[c].round(nd)

    mi, mspec, info["mira"] = mira(a)
    info["mira"]["n_z_gaia_gt2"] = int((mi.z_gaia > 2).sum())
    info["mira"]["n_z_gaia_lt_m2"] = int((mi.z_gaia < -2).sum())

    od.mkdir(parents=True)
    n = {
        "eb_century_ephemerides": write(eb, EB, od, "eb_century_ephemerides",
                                        "Century ephemerides of the 397 eclipsing binaries of the first search"),
        "eb_plate_model_only": write(po, PO, od, "eb_plate_model_only",
                                     "Eclipsing binaries detected only with the plate model"),
        "single_fades": write(f, FADE, od, "single_fades", "Single-fade passes of the fixed-rate and plate-model "
                                                           "searches"),
        "mira_period_changes": write(mi, mspec, od, "mira_period_changes",
                                     "Mira-like variables whose period changed between the plate eras"),
    }
    md = od / "plate_model"
    md.mkdir()
    for x in MODEL_FILES:
        shutil.copy2(ML / "plate_v2" / x, md / x)
    if pk:
        for fp in sorted(pk.glob("pred_keyed_*.parquet")):
            shutil.copy2(fp, md / fp.name)
        shutil.copy2(pk / "summary.json", md / "pred_keyed_summary.json")
    info.update(n_rows=n, plate_model_files=MODEL_FILES, predictions="keyed" if pk else "not included (pending SoC)")
    readme(od, a.tag, n, {"eb_century_ephemerides": EB, "eb_plate_model_only": PO, "single_fades": FADE,
                          "mira_period_changes": mspec}, bool(pk))
    (od / "release_info.json").write_text(json.dumps(info, indent=1))
    sums = []
    for fp in sorted(od.rglob("*")):
        if fp.is_file():
            sums.append(f"{hashlib.sha256(fp.read_bytes()).hexdigest()}  {fp.relative_to(od)}")
    (od / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    print(json.dumps(info, indent=1))
    print(f"-> {od}")


if __name__ == "__main__":
    main()
