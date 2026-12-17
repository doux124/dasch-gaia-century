import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ML = pathlib.Path.home() / "r1-gaia-data" / "ml"
MIRA_TAG = "v1"
T = {"plate": "v1", "eb": "v1", "learn": "v1", "fade": "v1", "cls": "v1", "figdata": "v1"}


def plate(od, chk):
    r = json.loads((ML / f"plate_{T['plate']}" / "report.json").read_text())
    names = {"global": "One rate for all plates", "v3_table": "Table: series x 2-yr x margin (paper)",
             "ml_plate_only": "Learned, plate features only", "ml": "Learned plate model"}
    rows = []
    v2 = "test_within_star" in r
    for k, lab in names.items():
        if v2:
            w, t = r["test_within_star"][k], r["test"][k]
            rows.append({"model": k, "label": lab, "within_star_auc": w["median_auc"], "auc_lo": w["boot90"][0],
                         "auc_hi": w["boot90"][1], "log_loss": t["log_loss"], "brier": t["brier"], "auc_pooled": t["auc"]})
        else:
            s = r["test_star_scaled"][k]
            rows.append({"model": k, "label": lab, "within_star_auc": s["median_within_star_auc"], "log_loss": s["log_loss"],
                         "brier": s["brier"], "auc_pooled": s["auc"]})
    m = pd.DataFrame(rows).set_index("model")
    m.reset_index().to_csv(od / "plate_metrics.csv", index=False)
    chk["plate_within_auc_ml"] = float(m.loc["ml", "within_star_auc"])
    chk["plate_within_auc_v3"] = float(m.loc["v3_table", "within_star_auc"])
    chk["plate_within_auc_plateonly"] = float(m.loc["ml_plate_only", "within_star_auc"])
    chk["plate_logloss_ml"] = float(m.loc["ml", "log_loss"])
    chk["plate_logloss_v3"] = float(m.loc["v3_table", "log_loss"])
    chk["plate_n_rows"] = r["n_rows"]
    cal = pd.read_csv(ML / f"plate_{T['plate']}" / "eval_calibration.csv")
    cal.to_csv(od / "plate_calibration.csv", index=False)
    fam = {"e_": "Other stars on the same exposure", "p_": "Other stars on the same plate",
           "ns_": "Same night and series", "n_": "Same night", "soft": "Star: flag rates", "rej": "Star: flag rates"}
    imp = pd.Series(r["miss_importance_gain_top"]).rename("gain").reset_index().rename(columns={"index": "feature"})
    imp.to_csv(od / "plate_importance_top.csv", index=False)
    mt = r["mag_test"]
    pd.DataFrame([{"errors": k, **v} for k, v in mt.items() if isinstance(v, dict)]).to_csv(od / "plate_magtails.csv",
                                                                                            index=False)
    chk["mag_gt3_ml"], chk["mag_gt3_dasch"] = mt["ml_quantiles"]["frac_abs_z_gt3"], mt["dasch_err"]["frac_abs_z_gt3"]
    lk = pd.read_csv(ML / f"plate_{T['plate']}" / "leak_check.csv")
    lk["k"] = lk.faint * lk.n
    lk["pn"] = lk.p * lk.n
    g = lk.groupby("where")[["n", "k", "pn"]].sum()
    g["obs"], g["pred"] = g.k / g.n, g.pn / g.n
    g.reset_index().to_csv(od / "plate_leak.csv", index=False)
    lk.to_csv(od / "plate_leak_stars.csv", index=False)
    chk["leak_obs_in"], chk["leak_pred_in"] = float(g.loc["in", "obs"]), float(g.loc["in", "pred"])
    chk["leak_obs_out"], chk["leak_pred_out"] = float(g.loc["out", "obs"]), float(g.loc["out", "pred"])
    chk["leak_n_stars"] = int(lk.id.nunique())


def eclipses(od, chk):
    ld = ML / f"eb_{T['eb']}" / f"learn_{T['learn']}"
    r = json.loads((ld / "report.json").read_text())
    rec = pd.read_csv(ld / "recovery.csv")
    long = rec.melt(id_vars=["method", "shape", "depth"], var_name="bin", value_name="rec")
    long.to_csv(od / "eb_recovery.csv", index=False)
    tg = pd.read_csv(ld / "targets.csv")
    tg.to_csv(od / "eb_targets.csv", index=False)
    chk["eb_targets"] = r["targets"]
    chk["eb_thr"] = r["thresholds"] if "thresholds" in r else {k: r[k]["thr"] for k in ("paper", "plate", "gbm", "cnn")}
    chk["eb_repro"] = r["reproduce_table2"]
    chk["eb_recovery_all"] = r["recovery_all"]
    chk["eb_gbm_importance_top"] = r["gbm_importance_top"]
    t = pd.read_parquet(ML / f"eb_{T['eb']}" / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f, columns=["task", "z_b", "z_m", "z_bp", "z_mp", "n_det_in_true"])
                   for f in sorted((ML / f"eb_{T['eb']}").glob("scan_*.parquet"))])
    d = t[(t.set == "test")].merge(s, on="task")
    d = d.sample(frac=1.0, random_state=1)
    d = d[d.groupby(["shape", "depth"], dropna=False).cumcount() < 3000]
    d[["shape", "depth", "rep", "z_b", "z_m", "z_bp", "z_mp", "n_det_in_true"]].to_csv(od / "eb_scores_sample.csv",
                                                                                       index=False)


def fades(od, chk):
    fd = ML / f"fade_{T['fade']}"
    r = json.loads((fd / "report.json").read_text())
    pd.read_csv(fd / "recovery.csv").to_csv(od / "fade_recovery.csv", index=False)
    v = pd.read_csv(fd / "fade_vsx.csv")
    v.to_csv(od / "fade_passes_vsx.csv", index=False)
    pd.read_csv(fd / "screen_null_bp.csv").to_csv(od / "fade_screen_null.csv", index=False)
    all_ = fd / "fade_vsx_all.csv"
    if all_.exists():
        a = pd.read_csv(all_)
        sb = pd.read_csv(fd / "screen_bp.csv")[["id", "keep_bpwin"]]
        a = a.merge(sb, on="id", how="left")
        a["kept_v1"] = a.pass_v1.astype(bool) & a.screen_keep.fillna(False).astype(bool)
        a["kept_bp"] = a.pass_bp.astype(bool) & a.keep_bpwin.fillna(False).astype(bool)
        a.to_csv(od / "fade_all_vsx.csv", index=False)
        t = a.vsx_type.fillna("").str.replace(":", "", regex=False)
        cls = np.select([t.str.contains("RCB"), t.str.contains("UXOR|INSA|INSB|ISA|ISB|YSO|CTTS|ORION|^IN", regex=True),
                         t.str.contains("ZAND"), t.str.match(r"^E"), t == ""],
                        ["R CrB", "Young star", "Symbiotic", "Eclipsing binary", "No VSX entry"], "Other")
        a["fclass"] = cls
        rows = []
        for c in ("R CrB", "Young star", "Symbiotic", "Eclipsing binary", "Other", "No VSX entry"):
            x = a[a.fclass == c]
            rows.append({"class": c, "n": len(x), "pass_v1": int(x.pass_v1.sum()), "pass_bp": int(x.pass_bp.sum()),
                         "kept_v1": int(x.kept_v1.sum()), "kept_bp": int(x.kept_bp.sum())})
        pd.DataFrame(rows).to_csv(od / "fade_known_classes.csv", index=False)
        chk["fade_known_classes"] = rows
    chk["fade_report"] = {k: r[k] for k in ("v1", "bp", "A2_repro", "n_null", "n_inj", "n_A2")}
    chk["fade_screen"] = json.loads((fd / "screen_bp.json").read_text())


def classify(od, chk):
    cd = ML / f"cls_{T['cls']}"
    td = cd / f"train_{T['cls']}"
    r = json.loads((td / "report.json").read_text())
    rows = []
    for m in ("gbm", "cnn", "base", "ensemble"):
        if m not in r:
            continue
        for c, v in r[m].get("recall", {}).items():
            rows.append({"model": m, "class": c, "recall": v, "precision": r[m]["precision"][c]})
    pd.DataFrame(rows).to_csv(od / "cls_recall.csv", index=False)
    labs = ["A1", "A2", "B", "D"]
    cm = pd.DataFrame(r["gbm"]["confusion"], index=labs, columns=labs).stack().rename("n").reset_index()
    cm.columns = ["true", "pred", "n"]
    cm.to_csv(od / "cls_confusion_gbm.csv", index=False)
    ef = cd / f"embed_{T['cls']}.parquet"
    if ef.exists():
        e = pd.read_parquet(ef)
        o = pd.read_parquet(td / "oof.parquet")[["id", "p_ens_A1", "p_ens_A2", "p_ens_B", "p_ens_D"]]
        e.merge(o, on="id", how="left").to_csv(od / "cls_embed.csv", index=False)
    chk["cls"] = {m: {"macro_f1": r[m]["macro_f1"], "accuracy": r[m]["accuracy"]} for m in ("gbm", "cnn", "base")
                  if m in r}
    chk["cls_n"] = r["by_class"]
    v = td / "controls_vsx.json"
    if v.exists():
        chk["cls_controls_vsx"] = json.loads(v.read_text())


def mira(od, chk):
    md = ML / f"mira_{MIRA_TAG}"
    if not (md / "report.json").exists():
        print("mira report missing, skipped")
        return
    r = json.loads((md / "report.json").read_text())
    chk["mira"] = r
    sim = pd.read_parquet(md / "sim.parquet")
    keep = ["task", "sid", "rate_inj", "P0", "p_gaia", "rate_dd", "v2_both", "rate_gp", "rate_gp_se", "z_gp",
            "gp_P_early", "gp_P_late", "v2_P_early", "v2_P_late", "gp_sint_early", "gp_sint_late"]
    sim[[c for c in keep if c in sim.columns]].to_csv(od / "mira_sim.csv", index=False)
    pd.read_csv(md / "real.csv").to_csv(od / "mira_real.csv", index=False)


def examples(od, chk):
    fd = ML / f"figdata_{T['figdata']}"
    r = pd.read_parquet(fd / "examples_rows.parquet")
    keep = ["id", "year", "series", "det", "mag", "lim", "err", "p_faint", "q16", "q50", "q84"]
    r[keep].to_csv(od / "examples_rows.csv", index=False)
    pd.read_csv(fd / "examples_stars.csv").to_csv(od / "examples_stars.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mira-tag", default="v1")
    for k in T:
        ap.add_argument(f"--{k}-tag", default="v1")
    a = ap.parse_args()
    global MIRA_TAG
    MIRA_TAG = a.mira_tag
    for k in T:
        T[k] = getattr(a, f"{k}_tag")
    print("inputs:", T, flush=True)
    od = ML / f"gallerydata_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    od.mkdir(parents=True)
    chk = {}
    for f in (plate, eclipses, fades, classify, mira, examples):
        f(od, chk)
        print(f.__name__, "done", flush=True)
    def nonan(x):
        if isinstance(x, dict):
            return {k: nonan(v) for k, v in x.items()}
        if isinstance(x, list):
            return [nonan(v) for v in x]
        return None if isinstance(x, float) and x != x else x
    (od / "checks.json").write_text(json.dumps(nonan(json.loads(json.dumps(chk, default=float))), indent=1))
    print(f"-> {od}")


if __name__ == "__main__":
    main()
