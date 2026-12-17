import argparse
import pathlib
import shutil
import sys

import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
P = HOME / "paper"
ML = HOME / "ml"
MODEL_FILES = ["model_miss.txt", "model_miss_plateonly.txt", "model_q16.txt", "model_q50.txt", "model_q84.txt",
               *[f"pred_{j:03d}.parquet" for j in range(8)], "report.json", "eval_calibration.csv", "leak_check.csv",
               "rmax.json", "expo_meta.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mira-table", required=True, help="mira_table.py output folder under ~/r1-gaia-data/paper")
    ap.add_argument("--gcvs", required=True, help="gcvs_mira.py output folder under ~/r1-gaia-data/paper")
    ap.add_argument("--model-dir", default=str(ML / "plate_v1"))
    ap.add_argument("--skip-model", action="store_true")
    a = ap.parse_args()
    od = P / f"release_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; use a new tag")
    md = pathlib.Path(a.model_dir)
    missing = [f for f in MODEL_FILES if not (md / f).exists()]
    if missing and not a.skip_model:
        sys.exit(f"model files missing in {md}: {missing}")

    eb = pd.read_csv(P / "release_v5_2026-12-12" / "eb_century_ephemerides.csv")
    assert len(eb) == 397
    t = pd.read_csv(ML / "gallerydata_v2" / "eb_targets.csv")
    assert t.pass_v1.sum() == 397 and t.pass_plate.sum() == 443
    new = t[t.pass_plate & ~t.pass_v1].copy()
    new.insert(0, "gaia_dr4_source_id", new.id.str.replace("gdr4_", "", regex=False).astype("int64"))
    new = new.rename(columns={"P0": "p_gaia_d", "dur": "eclipse_width_phase", "depth_gaia": "gaia_depth_mag",
                              "n_rows": "n_exposures", "n_det": "n_detections",
                              "z_b": "z_faint_fixed", "z_m": "z_offset_fixed", "z_bp": "z_faint_plate_model",
                              "z_mp": "z_offset_plate_model", "pass_paper": "pass_fixed_rates",
                              "pass_plate": "pass_plate_model"})
    new = new[["gaia_dr4_source_id", "p_gaia_d", "eclipse_width_phase", "gaia_depth_mag", "n_exposures",
               "n_detections", "z_faint_fixed", "z_offset_fixed", "z_faint_plate_model", "z_offset_plate_model",
               "pass_fixed_rates", "pass_plate_model"]]

    f = pd.read_csv(ML / "fade_v1" / "fade_vsx.csv")
    assert f.pass_paper.sum() == 33 and f.pass_bp.sum() == 55
    f.insert(0, "gaia_dr4_source_id", f.id.str.replace("gdr4_", "", regex=False).astype("int64"))
    f = f.rename(columns={"G": "g_mag", "z_paper": "z_fixed", "cen_paper": "centre_year_fixed",
                          "dur_paper": "width_yr_fixed", "pass_paper": "pass_fixed_rates", "z_bp": "z_plate_model",
                          "cen_bp": "centre_year_plate_model", "dur_bp": "width_yr_plate_model",
                          "nin_bp": "n_plates_inside_plate_model", "ns_bp": "n_series_plate_model",
                          "pass_bp": "pass_plate_model", "contra_bpwin": "screen_contradicted_share",
                          "faint_det_bpwin": "screen_faint_detection_share", "keep_bpwin": "kept_by_screen"})
    f = f[["gaia_dr4_source_id", "ra", "dec", "g_mag", "bp_rp", "z_fixed", "centre_year_fixed", "width_yr_fixed",
           "pass_fixed_rates", "z_plate_model", "centre_year_plate_model", "width_yr_plate_model",
           "n_plates_inside_plate_model", "n_series_plate_model", "pass_plate_model", "screen_contradicted_share",
           "screen_faint_detection_share", "kept_by_screen", "vsx_name", "vsx_type", "vsx_period", "vsx_sep"]]

    mi = pd.read_csv(P / a.mira_table / "mira_period_changes.csv")
    g = pd.read_csv(P / a.gcvs / "gcvs_mira.csv")
    refs = {}
    for ln in open(HOME / "reference" / "gcvs" / "refs.dat", encoding="latin-1"):
        refs.setdefault(ln[:5], ln[7:].strip())
    g["gcvs_period_ref"] = g.gcvs_refs.astype(str).str.split().str[0].map(lambda r: refs.get(r, ""))
    gk = g[["gaia_dr4_source_id", "gcvs_name", "gcvs_type", "gcvs_period_d", "gcvs_epoch_jd", "gcvs_period_ref"]]
    n = len(mi)
    mi = mi.merge(gk, on="gaia_dr4_source_id", how="left")
    assert len(mi) == n and len(g) == n

    od.mkdir(parents=True)
    eb.to_csv(od / "eb_century_ephemerides.csv", index=False)
    new.to_csv(od / "eb_plate_model_only.csv", index=False)
    f.to_csv(od / "single_fades.csv", index=False)
    mi.to_csv(od / "mira_period_changes.csv", index=False)
    if not missing:
        (od / "plate_model").mkdir()
        for x in MODEL_FILES:
            shutil.copy2(md / x, od / "plate_model" / x)
    print(od, "eb", eb.shape, "eb_plate_model_only", new.shape, "single_fades", f.shape, "mira", mi.shape,
          "model", "skipped" if missing else "copied")


if __name__ == "__main__":
    main()
