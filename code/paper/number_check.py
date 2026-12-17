import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
ML, P = HOME / "ml", HOME / "paper"
MS = pathlib.Path(__file__).resolve().parents[2] / "manuscript" / "paper_2026-12"
JD_GAIA = 2455197.5
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
         18: "eighteen", 19: "nineteen"}


TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def words(k):
    if k in WORDS:
        return WORDS[k]
    return TENS[k // 10] + (f"-{WORDS.get(k % 10, '')}" if k % 10 else "")


def j(path):
    return json.loads((HOME / path).read_text())


def n(x):
    return f"{int(round(x)):,}"


def f(x, nd):
    return f"{x:.{nd}f}"


def pc(x, nd=0):
    return f"{100 * x:.{nd}f}"


class Checker:
    def __init__(self, tex):
        self.tex = tex
        self.rows = []
        self.spans = []

    def __call__(self, section, phrase, note=""):
        i = self.tex.find(phrase)
        ok = i >= 0
        if ok:
            self.spans.append((i, i + len(phrase)))
        self.rows.append((section, ok, phrase, note))

    def value(self, section, label, got, want, note=""):
        self.rows.append((section, got == want, f"{label}: data {got} / text {want}", note))

    def row(self, section, label, cells, line, idx):
        got = [x.strip() for x in line.rstrip().rstrip("\\").split(" & ")]
        want = [got[i] if i < len(got) else "" for i in idx]
        ok = want == cells
        if ok:
            i = self.tex.find(line)
            self.spans.append((i, i + len(line)))
        self.rows.append((section, ok, f"{label}: {' & '.join(cells)}" + ("" if ok else f" (text: {' & '.join(want)})"),
                          ""))


def checks(c, tc_tag):
    d = j("paper/data_stats_v1_2026-12-11.json")
    tt = d["targets_total"]
    c("data", f"The selection yielded {n(d['A1']['n_targets'])} Tier A1 eclipsing binaries, "
              f"{n(d['B']['n_targets'])} Tier B long-period variables")
    c("data", f"{n(d['A2']['n_targets'])} Tier A2 single-dip candidates of 31,064 and {n(d['D']['n_targets'])} controls")
    c("data", f"Of the {n(tt['n_targets'])} targets, {n(tt['n_lc'])} had plate light curves")
    c("data", f"The light curves comprised {tt['exposures'] / 1e6:.1f} million exposures "
              f"({tt['raw_detections'] / 1e6:.2f} million raw detections and {tt['upper_limits'] / 1e6:.1f} million "
              f"upper limits)")
    c("data", f"In total, {n(tt['n_usable'])} targets and {n(d['D']['n_usable'])} controls had usable light curves")
    c("abstract", f"for {n(tt['n_targets'])} variables and {n(d['D']['n_targets'])} constant stars")
    bsel = json.loads((HOME / "gaia_dr4" / "tier_b_sel_2026-12-02.meta.json").read_text())["counts"]
    assert bsel["kept"] == d["B"]["n_targets"]
    c("data", f"{n(d['B']['n_targets'])} Tier B long-period variables of the {n(bsel['input'])} with a model mean $G$")
    mp = pd.read_csv(HOME / "dasch" / "targets" / "tier_d_2026-12-04_map.csv")
    mp = mp[mp.control_id.notna()]
    c("data", f"at a median separation of {mp.sep_arcmin.median():.0f}$'$ and a median $|\\Delta\\mathrm{{BP}}|$ of "
              f"{mp.dbp.abs().median():.2f}\\,mag")
    nolc = {t: 1 - d[t]["n_lc"] / d[t]["n_targets"] for t in ("A1", "B")}
    c("data", f"more often among the red long-period variables than among the binaries ({pc(nolc['B'], 1)}\\% versus "
              f"{pc(nolc['A1'], 1)}\\%)")
    tg = ("A1", "A2", "B")
    raw = sum(d[t]["raw_detections"] for t in tg)
    c("data", f"About {pc(sum(d[t]['clean_detections'] for t in tg) / raw)}\\% of raw detections survived cleaning, and "
              f"{pc(sum(d[t]['good_detections'] for t in tg) / raw)}\\% survived in the stricter subset")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from data_stats import stats
    sm = pd.read_parquet(HOME / "dasch" / "clean" / "summary_v1_2026-12-04.parquet")
    us = pd.concat([stats(pd.read_csv(HOME / "dasch" / "targets" / f"tier_{t}_2026-12-02.csv"), sm)[1]
                    for t in ("a1", "a2", "b")])
    us = us[us.usable]
    c("data", f"with a median span of {(us.year_max - us.year_min).median():.0f} years")
    ub = pd.read_csv(P / "usable_by_bmag_v1_2026-12-11.csv")
    ub = ub[ub.tier.isin(tg)].assign(k=lambda x: x.n * x.usable_share)

    def share(lo, hi):
        x = ub[(ub.b_lo >= lo) & (ub.b_hi <= hi)].groupby("tier")[["k", "n"]].sum()
        return x.k / x.n
    s14, s15, s16, s17 = share(0, 14), share(15, 16), share(16, 17), share(17, 30)
    c("data", f"In each tier, {pc(s14.min())}--{pc(s14.max())}\\% of targets brighter than $B=14$ were usable, compared "
              f"with {pc(s15.min())}--{pc(s15.max())}\\% at $B=15$--16, {pc(s16.min())}--{pc(s16.max())}\\% at $B=16$--17 "
              f"and at most {pc(s17.max())}\\% fainter")

    r = j("ml/plate_v2/report.json")
    w = r["test_within_star"]
    ck = j("ml/gallerydata_v5/checks.json")
    c("plate", f"On the {r['n_rows']['test'] / 1e6:.2f} million covered exposures of the test-half controls")
    c("plate", f"median AUROC of {f(w['ml']['median_auc'], 3)} (90\\% interval {f(w['ml']['boot90'][0], 3)}--"
               f"{f(w['ml']['boot90'][1], 3)}, over {n(w['ml']['n_stars'])} stars")
    c("plate", f"compared with {f(w['v3_table']['median_auc'], 3)} for the table by series, two-year bin and margin, "
               f"{f(w['v2_table']['median_auc'], 3)} for the table by series and margin and "
               f"{f(w['global']['median_auc'], 2)} for one global rate")
    c("plate", f"Its log loss was {f(r['test']['ml']['log_loss'], 3)}, compared with "
               f"{f(r['test']['v3_table']['log_loss'], 3)} for the better table, and its pooled AUROC over all "
               f"exposures was {f(r['test']['ml']['auc'], 3)}")
    c("plate", f"the median AUROC fell to {f(w['ml_plate_only']['median_auc'], 3)}")
    c("plate", f"the mean predicted rate was {f(r['test']['ml']['mean_p'], 3)} against "
               f"{f(r['test']['ml']['mean_y'], 3)} observed")
    c("abstract", f"with a median area under the receiver operating characteristic curve of "
                  f"{f(w['ml']['median_auc'], 2)}, against {f(w['v3_table']['median_auc'], 2)} for tabulated rates")
    c("plate", f"the predicted 16th to 84th percentile range contained {pc(r['mag_test']['coverage_16_84'], 1)}\\% of "
               f"test-half magnitudes")
    mt = pd.read_csv(ML / "gallerydata_v5" / "plate_magtails.csv").set_index("errors").frac_abs_z_gt3
    assert abs(mt["ml_quantiles"] - ck["mag_gt3_ml"]) < 1e-12
    c("plate", f"compared with {pc(mt['star_mad'], 1)}\\% when scaled by the scatter of each star")
    gi = r["miss_importance_gain_top"]
    gs = 1.0
    c("plate", f"flagged as blended ({pc(gi['soft_26'] / gs)}\\% of the total gain) or as having a large radial correction "
               f"({pc(gi['soft_23'] / gs)}\\%), the share of other controls faint on the same exposure "
               f"({pc(gi['e_ffrac'] / gs)}\\%), the margin between the plate limit and the star ({pc(gi['margin'] / gs)}\\%) "
               f"and the plate series ({pc(gi['scode'] / gs)}\\%)")
    cal = pd.read_csv(ML / "plate_v2" / "eval_calibration.csv")
    assert len(cal) == 20
    c("plate", f"({f(cal.p[7], 4)} predicted versus {f(cal.y[7], 4)} observed in the eighth twentieth of predictions) and "
               f"lower up to 0.8 ({f(cal.p[17], 2)} versus {f(cal.y[17], 2)} in the third-highest twentieth)")
    ls = pd.read_csv(ML / "gallerydata_v5" / "plate_leak_stars.csv").pivot(index="id", columns="where",
                                                                            values=["off", "q50", "n_det"])
    ok = (ls["n_det"]["in"] >= 5) & (ls["n_det"]["out"] >= 5)
    do, dq = (ls["off"]["in"] - ls["off"]["out"])[ok], (ls["q50"]["in"] - ls["q50"]["out"])[ok]
    c("plate", f"the observed magnitude offset was a median {f(do.median(), 2)}\\,mag fainter inside the eclipses than "
               f"outside them (16th to 84th percentiles over {ok.sum()} binaries, {f(do.quantile(0.16), 2)} to "
               f"{f(do.quantile(0.84), 2)}\\,mag), whereas the predicted median offset differed by "
               f"${f(dq.median(), 3)}$\\,mag (${f(dq.quantile(0.16), 3)}$ to $+{f(dq.quantile(0.84), 3)}$\\,mag)")
    c("plate", f"{pc(ck['mag_gt3_ml'], 1)}\\% of standardised offsets lay beyond 3$\\sigma$")
    c("plate", f"and {pc(ck['mag_gt3_dasch'], 1)}\\% when scaled by the DASCH errors")
    c("plate", f"Inside the eclipses of the {ck['leak_n_stars']} binaries found by the first eclipse search, "
               f"{pc(ck['leak_obs_in'], 1)}\\% of covered exposures were faint and {pc(ck['leak_pred_in'], 1)}\\% were "
               f"predicted, compared with {pc(ck['leak_obs_out'], 1)}\\% and {pc(ck['leak_pred_out'], 1)}\\% outside them")
    for k, key in (("ml", "plate_within_auc_ml"), ("v3_table", "plate_within_auc_v3"),
                   ("ml_plate_only", "plate_within_auc_plateonly")):
        c.value("figure 1b", f"AUROC {k} (gallerydata_v5 vs plate_v2 report)", f(ck[key], 3),
                f(w[k]["median_auc"], 3))

    g = pd.read_csv(ML / "gallerydata_v5" / "eb_targets.csv")
    c("eb", f"Of the {n(len(g))} usable Tier A1 stars with a Gaia eclipse model, {g.pass_v1.sum()} passed the first "
            f"search")
    c("eb", f"{g.pass_plate.sum()} passed with the plate-model scores and {g.pass_paper.sum()} with the fixed-rate "
            f"scores")
    c("eb", f"Of the {g.pass_v1.sum()} binaries of the first search, {(g.pass_v1 & g.pass_plate).sum()} also passed with "
            f"the plate-model scores, while {(g.pass_plate & ~g.pass_v1).sum()} passed only with them")
    c("eb", f"passed {g.pass_gbm.sum()} (LightGBM) and {g.pass_cnn.sum()} (convolutional network) of the real binaries")
    c("discussion", f"the plates showed the eclipses of {g.pass_plate.sum()} binaries rather than {g.pass_paper.sum()}")
    c.value("figure 1a", "usable Tier A1 binaries in the caption", f"{len(g):,}", "2,470")
    c("eb", f"{g.pass_v1.sum()} passed the first search, compared with {0.01 * len(g):.0f} expected by chance")
    e7 = pd.read_csv(P / "release_v7a_2026-12-15" / "eb_century_ephemerides.csv")
    gx = g[g.pass_v1].assign(gaia_dr4_source_id=lambda x: x.id.str[5:].astype("int64")).merge(e7, on="gaia_dr4_source_id")
    assert len(gx) == g.pass_v1.sum()
    kv, lost = gx.known_variable_outside_gaia.astype(bool), ~gx.pass_plate
    c("eb", f"as {kv[lost].sum()} of {lost.sum()} were listed as variable outside Gaia, compared with {kv[~lost].sum()} of "
            f"{(~lost).sum()}")
    er = pd.read_csv(ML / "gallerydata_v5" / "eb_recovery.csv").set_index(["method", "shape", "depth", "bin"]).rec
    R = lambda m, sh, dp, b: pc(er[(m, sh, dp, b)])
    c("eb", f"For box-shaped eclipses of 0.3\\,mag, recovery rose from {R('paper', 'box', 0.3, '10-19')}\\% to "
            f"{R('plate', 'box', 0.3, '10-19')}\\% with 10--19 detections in eclipse and from "
            f"{R('paper', 'box', 0.3, '5-9')}\\% to {R('plate', 'box', 0.3, '5-9')}\\% with 5--9")
    c("eb", f"For rounded eclipses of 0.3\\,mag, it rose from {R('paper', 'cos', 0.3, '10-19')}\\% to "
            f"{R('plate', 'cos', 0.3, '10-19')}\\% with 10--19 detections and from {R('paper', 'cos', 0.3, '20-39')}\\% "
            f"to {R('plate', 'cos', 0.3, '20-39')}\\% with 20--39, and for rounded eclipses of 0.5\\,mag from "
            f"{R('paper', 'cos', 0.5, '10-19')}\\% to {R('plate', 'cos', 0.5, '10-19')}\\% with 10--19")
    dd = [100 * (er[("paper", sh, dp, "all")] - er[("plate", sh, dp, "all")]) for sh in ("box", "cos") for dp in (0.75, 1.0)]
    assert min(dd) > 0
    c("eb", f"Eclipses of 0.75\\,mag or deeper were recovered slightly less often with the plate model, by at most "
            f"{max(dd):.1f} percentage points")
    G = lambda sh, dp: 100 * (er[("plate", sh, dp, "all")] - er[("paper", sh, dp, "all")])
    c("eb", f"Over all injections, recovery rose by {G('cos', 0.3):.0f} percentage points for rounded eclipses of 0.3\\,mag "
            f"and by {G('box', 0.3):.0f} points for box-shaped eclipses of 0.3\\,mag and rounded eclipses of 0.5\\,mag")
    assert f"{G('box', 0.3):.0f}" == f"{G('cos', 0.5):.0f}"
    lo = min(R(m, "cos", 0.3, "10-19") for m in ("gbm", "cnn")); hi = max(R(m, "cos", 0.3, "10-19") for m in ("gbm", "cnn"))
    assert {R(m, "cos", 0.3, "20-39") for m in ("gbm", "cnn")} == {R("gbm", "cos", 0.3, "20-39")}
    assert {R(m, "box", d_, "all") for m in ("gbm", "cnn") for d_ in (0.75,)} == {R("gbm", "box", 0.75, "all")}
    assert R("cnn", "box", 1.0, "all") == R("gbm", "box", 1.0, "all")
    c("eb", f"They recovered more rounded eclipses of 0.3\\,mag ({lo}--{hi}\\% versus {R('plate', 'cos', 0.3, '10-19')}\\% "
            f"with 10--19 detections in eclipse, and {R('gbm', 'cos', 0.3, '20-39')}\\% versus "
            f"{R('plate', 'cos', 0.3, '20-39')}\\% with 20--39), but fewer box-shaped eclipses of 0.75 and 1\\,mag "
            f"({R('gbm', 'box', 0.75, 'all')}\\% and {R('gbm', 'box', 1.0, 'all')}\\% versus "
            f"{R('plate', 'box', 0.75, 'all')}\\% and {R('plate', 'box', 1.0, 'all')}\\%)")

    m = j("ml/eb_v2/masknull_v1/eval_v1/report.json")
    u, k_ = m["unmasked"]["ALL"], m["masked"]["ALL"]
    c("eb", f"the binaries passed {f(u['paper']['inflation'], 1)} times as often as the controls with the fixed-rate "
            f"scores ({pc(u['paper']['far_target'], 1)}\\% versus {pc(u['paper']['far_control'], 2)}\\% of scans) and "
            f"{f(u['plate']['inflation'], 1)} times as often with the plate-model scores "
            f"({pc(u['plate']['far_target'], 1)}\\% versus {pc(u['plate']['far_control'], 2)}\\%), and target-calibrated "
            f"thresholds passed {u['paper']['n_pass_tc']} and {u['plate']['n_pass_tc']} binaries")
    c("eb", f"the binaries passed {f(k_['paper']['inflation'], 1)} times as often as the controls with the fixed-rate "
            f"scores ({pc(k_['paper']['far_target'], 2)}\\% versus {pc(k_['paper']['far_control'], 2)}\\%) and "
            f"{f(k_['plate']['inflation'], 1)} times as often with the plate-model scores "
            f"({pc(k_['plate']['far_target'], 2)}\\% versus {pc(k_['plate']['far_control'], 2)}\\%)")
    tc = pd.read_csv(ML / "eb_v2" / "masknull_v1" / f"targets_tc_{tc_tag}.csv")
    c("eb", f"The target-calibrated thresholds then passed {tc.pass_paper_tc.sum()} binaries with the fixed-rate scores "
            f"and {tc.pass_plate_tc.sum()} with the plate-model scores, {(tc.pass_paper_tc & tc.pass_plate_tc).sum()} of "
            f"them with both")
    assert tc.pass_paper_tc.sum() == k_["paper"]["n_pass_tc"] and tc.pass_plate_tc.sum() == k_["plate"]["n_pass_tc"]
    c("abstract", f"found {k_['plate']['n_pass_tc']} eclipses with the model and {k_['paper']['n_pass_tc']} with fixed "
                  f"rates")
    rec = pd.read_csv(ML / "eb_v2" / "masknull_v1" / "eval_v1" / "recovery.csv")
    rec = rec[(rec.null == "masked") & (rec.half == "ALL")].set_index(["method", "shape", "depth"])
    rp, rf = rec.loc[("plate_tc", "box", 0.3)], rec.loc[("paper_tc", "box", 0.3)]
    c("eb", f"for example {pc(rp['10-19'])}\\% of box-shaped eclipses of 0.3\\,mag with 10--19 detections against "
            f"{pc(rf['10-19'])}\\%")
    c("eb", f"its mean recovery over the eight injected shapes and depths was {pc(k_['plate']['rec_tc_mean8'])}\\%, "
            f"against {pc(k_['paper']['rec_tc_mean8'])}\\%")
    tp, tf = k_["plate"]["thr_tc"], k_["paper"]["thr_tc"]
    c("table 2", f"fixed: $z_b\\ge{f(tf[0], 2)}$ or $z_m\\ge{f(tf[1], 2)}$; plate model: $z_{{bp}}\\ge{f(tp[0], 1)}$ or "
                 f"$z_{{mp}}\\ge{f(tp[1], 2)}$")
    row = []
    for meth in ("paper_tc", "plate_tc"):
        b, cz = rec.loc[(meth, "box", 0.3)], rec.loc[(meth, "cos", 0.3)]
        row.append(f"box 0.3\\,mag: {pc(b['10-19'])}\\%, {pc(b['20-39'])}\\%, {pc(b['40+'])}\\%; rounded 0.3\\,mag: "
                   f"{pc(cz['10-19'])}\\%, {pc(cz['20-39'])}\\%, {pc(cz['40+'])}\\%")
    c("table 2", " & ".join(row))
    c("table 2", f"{n(k_['n_target_nulls'])} scans of the binaries")
    sp = m["masked"]["split"] if "split" in m["masked"] else None
    sp = m["masked"]["split"]
    c("eb", f"whose nulls passed in {pc(sp['plate']['detected'], 1)}\\% of scans with the plate-model scores and "
            f"{pc(sp['paper']['detected'], 1)}\\% with the fixed-rate scores, compared with "
            f"{pc(sp['plate']['undetected'], 2)}\\% and {pc(sp['paper']['undetected'], 2)}\\% for the other binaries")

    t1 = pd.read_csv(ML / "eb_v2" / "nulldiag_v1" / "tasks.csv")
    p1 = pd.read_csv(ML / "eb_v2" / "nulldiag_v1" / "plates.csv")
    fa = p1.merge(t1[["task", "fa"]], on="task", suffixes=("", "_t")) if "fa" not in p1 else p1
    near = fa.ph_widths.abs() < 0.75
    c("eb", f"In the {int(t1.fa.sum())} null scans of plate-detected binaries that passed, {pc(near[fa.fa].mean())}\\% "
            f"of the plates inside the trial eclipse lay within 0.75 eclipse widths of the detected eclipse of the "
            f"binary, compared with {pc(near[~fa.fa].mean())}\\% in the {int((~t1.fa).sum())} that did not pass")
    t2 = pd.read_csv(ML / "eb_v2" / "nulldiag_v2" / "tasks.csv")
    p2 = pd.read_csv(ML / "eb_v2" / "nulldiag_v2" / "plates.csv")
    c("app A", f"With the plate-model scores, {int(t2.fa.sum())} of the {len(t2)} nulls of plate-detected binaries "
               f"still passed")
    hf = t2[t2.fa & (t2.faint_rate > 0.5)]
    c("app A", f"{WORDS[len(hf)].capitalize()} came from {WORDS[hf.id.nunique()]} stars faint on more than half of "
               f"their covered plates ({pc(hf.faint_rate.min())}--{pc(hf.faint_rate.max())}\\%), where the model "
               f"predicted {pc(hf.mean_p.min())}--{pc(hf.mean_p.max())}\\%")
    fp = p2[p2["fa"] & p2["faint"] & p2["cov"]]
    nights = np.floor((fp.year - 2010.0) * 365.25 + JD_GAIA).nunique()
    c("app A", f"The {len(fp)} faint plates inside the trial eclipses of the {int(t2.fa.sum())} scans fell on {nights} "
               f"separate nights")

    c("app A", f"({n(m['n_binaries']['DEV'])} and {n(m['n_binaries']['EVAL'])} binaries)")
    s = j("ml/eb_v2/selfnull_v1/eval_v1/report.json")["eval_confirmatory"]
    c("app A", f"the second half then gave {s['plate_n_pass_tc']} binaries with the plate model and "
               f"{s['paper_n_pass_tc']} with the fixed rates (90\\% interval of the difference "
               f"${int(s['bootstrap']['diff_90'][0])}$ to {int(s['bootstrap']['diff_90'][1])})")
    e = m["eval_primary"]
    c("app A", f"the second half gave {e['plate_n_pass_tc']} binaries with the plate model and {e['paper_n_pass_tc']} "
               f"with the fixed rates (90\\% interval of the difference ${int(e['bootstrap']['diff_90'][0])}$ to "
               f"{int(e['bootstrap']['diff_90'][1])})")
    v = j("ml/eb_v2/var_v1/eval_v1/report.json")
    vt = pd.DataFrame(v["table"]).set_index(["set", "half"]).n_pass_tc
    c("app A", f"lowered the passes on the first half from {vt[('P0', 'DEV')]} to {vt[('PJ', 'DEV')]}")
    c("app A", f"raised them to {vt[('PS', 'DEV')]} and were chosen")
    ve = v["eval_primary"]
    c("app A", f"the plate model with per-series terms passed {ve['plate_n_pass_tc']} binaries and the fixed rates "
               f"{ve['paper_n_pass_tc']} (90\\% interval of the difference ${int(ve['bootstrap']['diff_90'][0])}$ to "
               f"{int(ve['bootstrap']['diff_90'][1])})")
    c("app A", f"gave {vt[('FS', 'ALL')]} binaries over both halves, compared with {vt[('PS', 'ALL')]} for the plate "
               f"model with them and {vt[('F0', 'ALL')]} for the fixed rates without them")
    c("app A", f"which was lower for the plate model ({pc(k_['plate']['far_control'], 2)}\\%) than for the fixed rates "
               f"({pc(k_['paper']['far_control'], 2)}\\%)")
    ef = equal_far()
    c("app A", f"the plate model passed {ef[('P0', 'ALL', 0.005)]} and {ef[('P0', 'ALL', 0.01)]} of the binaries, the "
               f"fixed rates {ef[('F0', 'ALL', 0.005)]} and {ef[('F0', 'ALL', 0.01)]}, and the fixed rates with "
               f"per-series terms {ef[('FS', 'ALL', 0.005)]} and {ef[('FS', 'ALL', 0.01)]}")
    c("app A", "On the second half alone, the corresponding numbers were "
               + ", ".join(f"{ef[(k, 'EVAL', 0.005)]} and {ef[(k, 'EVAL', 0.01)]}" for k in ("P0", "F0"))
               + f", and {ef[('FS', 'EVAL', 0.005)]} and {ef[('FS', 'EVAL', 0.01)]}")

    tr = j("ml/eb_v2/timing_v1/report.json")
    ts = pd.read_csv(ML / "eb_v2" / "timing_v1" / "stars.csv")
    tcmp = pd.read_csv(ML / "eb_v2" / "timing_v1" / "compare.csv")
    te = pd.read_parquet(ML / "eb_v2" / "timing_v1" / "eras.parquet")
    pe = te[te.era != "G"]
    nz, nb = int(pe.pass_z.sum()), int((pe.pass_z & pe.pass_null).sum())
    nfail = int((pe.pass_z & ~pe.pass_null & np.isfinite(pe.z_null_max)).sum())
    c("app A", f"The {tr['n_targets']} binaries that passed the target-calibrated thresholds of the plate model")
    c("app A", f"Of the {len(pe)} plate eras, {nz} passed the score threshold. Of these, {nb} also passed the check, "
               f"{nfail} failed it and {nz - nb - nfail}, mostly of wide eclipses, could not be checked")
    rr = np.abs(tcmp.dP) / tcmp.P_cent_err_formal
    c("app A", f"For the {len(tcmp)} of them that also had fixed-rate ephemerides, the two century periods differed by a "
               f"median of {f(np.median(rr), 2)} formal errors (at most {f(rr.max(), 2)}), and "
               f"{int((tcmp.eras_used == tcmp.eras).sum())} used the same eras")
    cen = ts[np.isfinite(ts.P_cent)]
    new = cen[cen.new]
    c("app A", f"{words(len(cen)).capitalize()} binaries gained century ephemerides")
    zs = np.sort(np.abs(new.z_P.values))
    gain = np.median(new.P_gaia_err / new.P_cent_err)
    c("app A", f"{WORDS[len(new)].capitalize()} of the {int(ts.new.sum())} binaries found only with the plate model "
               f"gained century ephemerides")
    c("app A", f"Their periods were a median {f(gain, 1)} times as precise as the Gaia DR4 periods and agreed with them "
               f"within two combined errors for {WORDS[int((zs < 2).sum())]}, while the other two differed by "
               f"{f(zs[-2], 1)} and {f(zs[-1], 1)} combined errors")
    ne = te[te.id.isin(ts.id[ts.new]) & (te.era != "G")]
    a, b_ = int(ne.pass_z.sum()), int((ne.pass_z & ne.pass_null).sum())
    fl = int((ne.pass_z & ~ne.pass_null & np.isfinite(ne.z_null_max)).sum())
    c("app A", f"Of the {a} plate eras of the {int(ts.new.sum())} binaries that passed the score threshold, "
               f"{WORDS[b_]} passed the check, {WORDS[fl]} failed it and {WORDS[a - b_ - fl]} could not be checked")
    c("eb", f"{int(ts.new.sum())} passed its target-calibrated thresholds, and {WORDS[len(new)]} of these gained century "
            f"ephemerides")

    fr = j("ml/fade_v2/report.json")
    fv = pd.read_csv(ML / "fade_v2" / "fade_vsx.csv")
    fa_ = pd.read_csv(ML / "fade_v2" / "fade_vsx_all.csv")
    c("fade", f"Of the {n(fr['n_A2'])} usable single-dip candidates with enough covered exposures, {fr['v1']['A2_pass']} "
              f"passed the fixed-rate search and {fr['bp']['A2_pass']} the plate-model search, compared with about "
              f"{fr['v1']['A2_expected_false']:.0f} expected in each")
    c("fade", f"The screen kept {WORDS[int((fv.pass_paper & fv.screen_keep).sum())]} of the {int(fv.pass_paper.sum())} "
              f"fixed-rate passes and {int((fv.pass_bp & fv.keep_bpwin).sum())} of the {int(fv.pass_bp.sum())} "
              f"plate-model passes")
    rcb = fa_[fa_.vsx_type.astype(str).str.contains("RCB")]
    c("abstract", f"flagged {int(rcb.pass_bp.sum())} of {len(rcb)} known R Coronae Borealis stars among single-dip "
                  f"candidates ({WORDS[int(rcb.pass_paper.sum())]} with fixed rates)")
    c("table 2", f"fixed: $z\\ge{f(fr['v1']['thr_far_1pct_2series'], 1)}$; plate model: "
                 f"$z_{{bp}}\\ge{f(fr['bp']['thr_far_1pct_2series'], 1)}$")
    frec = pd.read_csv(ML / "fade_v2" / "recovery.csv")
    frec = frec[frec.depth >= 1.0].assign(k=lambda d: d["mean"] * d["size"]).groupby(["score", "nb"])[["k", "size"]].sum()
    pool = (frec.k / frec["size"]).to_dict()
    rv = {x: pool[("v1", x)] for x in ("10-19", "20-39", "40-79", ">=80")}
    rb = {x: pool[("bp", x)] for x in ("10-19", "20-39", "40-79", ">=80")}
    keys = ("10-19", "20-39", "40-79", ">=80")
    c("table 2", f"$\\ge$1\\,mag: {', '.join(pc(rv[x]) + chr(92) + '%' for x in keys)} for 10--19, 20--39, 40--79, "
                 f"$\\ge$80 plates in the fade & $\\ge$1\\,mag: {', '.join(pc(rb[x]) + chr(92) + '%' for x in keys)}")
    c("table 2", f"Single-fade recovery from {n(fr['n_inj'])} injections into {n(fr['n_null'])} test-half controls")
    c("fade", f"the threshold of the plate-model score was {f(fr['bp']['thr_far_1pct_2series'], 1)}, against "
              f"{f(fr['v1']['thr_far_1pct_2series'], 1)} for the fixed-rate score on its own scale")
    c("fade", f"the recovery of fades of at least 1\\,mag rose from {pc(rv['10-19'])}\\% to {pc(rb['10-19'])}\\% with "
              f"10--19 plates inside the fade, from {pc(rv['20-39'])}\\% to {pc(rb['20-39'])}\\% with 20--39, from "
              f"{pc(rv['40-79'])}\\% to {pc(rb['40-79'])}\\% with 40--79 and from {pc(rv['>=80'])}\\% to "
              f"{pc(rb['>=80'])}\\% with 80 or more")
    ni = pd.read_csv(ML / "fade_v2" / "recovery.csv")
    ni = ni[ni.depth >= 1.0].groupby("score")["size"].sum()
    assert ni["v1"] == ni["bp"] and ni.index.size == 2
    c("figure 2c", f"Recovery of {n(ni['bp'])} fades of 1--2.5\\,mag injected into control stars")
    sb = j("ml/fade_v2/screen_bp.json")
    assert sb["v1"]["null_false_alarms"] == sb["bp"]["null_false_alarms"]
    assert sb["v1"]["null_kept_by_screen"] == sb["bp"]["null_kept_by_screen"] == 0
    c("fade", f"(median share {f(sb['bp']['null_median_contra'], 2)} versus {f(sb['v1']['null_median_contra'], 2)}), and "
              f"the screen kept none of the {sb['v1']['null_false_alarms']} control false alarms of either search")
    k6, k15 = fv[fv.pass_paper & fv.screen_keep], fv[fv.pass_bp & fv.keep_bpwin]
    ty6, ty15 = k6.vsx_type.astype(str), k15.vsx_type.astype(str)
    yso = ty15.isin(["YSO", "UXOR", "CTTS/ROT"])
    assert set(k6.vsx_name[ty6 == "RCB"]) <= set(k15.vsx_name[ty15 == "RCB"])
    c("fade", f"VSX lists {WORDS[int((ty6 == 'RCB').sum())]} of the {WORDS[len(k6)]} as R Coronae Borealis (R CrB) stars")
    c("fade", f"Of the {len(k15)}, {WORDS[int((ty15 == 'RCB').sum())]} are R CrB stars in VSX")
    c("fade", f"{WORDS[int(yso.sum())]} are young stars")
    assert int((ty15 == "SR").sum()) == 1 and int(k15.vsx_name.isna().sum()) == 1
    eb_ = fa_[fa_.vsx_type.astype(str).str.startswith("E")]
    c("fade", f"Overall, VSX listed {len(rcb)} R CrB stars among the {n(fr['n_A2'])} candidates. The plate-model score "
              f"flagged {int(rcb.pass_bp.sum())} of them, compared with {WORDS[int(rcb.pass_paper.sum())]} for the fixed "
              f"rate, and it flagged fewer of the {len(eb_)} eclipsing binaries in VSX ({WORDS[int(eb_.pass_bp.sum())]} "
              f"versus {WORDS[int(eb_.pass_paper.sum())]})")
    keb = fv[fv.pass_bp & fv.keep_bpwin & fv.vsx_type.astype(str).str.startswith("E")]
    assert len(keb) == 0
    c("fade", f"The screen kept {WORDS[int((ty15 == 'RCB').sum())]} of the R CrB stars and none of the eclipsing binaries")

    eb = pd.read_csv(P / "release_v7a_2026-12-15" / "eb_century_ephemerides.csv")
    ce = eb[np.isfinite(eb.p_century_d)]
    rel_c, rel_g = ce.p_century_err_d / ce.p_century_d, ce.p_gaia_err_d / ce.p_gaia_d
    ratio = ce.p_gaia_err_d / ce.p_century_err_d

    def sci(x):
        e_ = int(np.floor(np.log10(x)))
        return f"{x / 10 ** e_:.1f}\\times10^{{{e_}}}"
    c("century", f"Of the {len(eb)} binaries of the first search, {len(ce)} had at least two eras and therefore a "
                 f"century ephemeris")
    c("century", f"with a median baseline of {np.median(ce.year_last - ce.year_first):.0f} years")
    c("century", f"the median relative error of $P_\\mathrm{{cent}}$ was ${sci(np.median(rel_c))}$, compared with "
                 f"${sci(np.median(rel_g))}$ for the Gaia DR4 period")
    c("century", f"the median gain in precision was a factor of {np.median(ratio):.1f}, the century period was the more "
                 f"precise for {int((ratio > 1).sum())} stars, and it was at least ten times as precise for "
                 f"{int((ratio >= 10).sum())}")
    zsc = (ce.p_century_d - ce.p_gaia_d) / np.hypot(ce.p_century_err_d, ce.p_gaia_err_d)
    big = ce[np.abs(zsc) > 3]
    c("century", f"by more than three combined errors for {len(big)} stars, {int((big.eras.str.len() == 2).sum())} of "
                 f"which were timed in only two eras")
    c("abstract", f"Plate eclipses gave century ephemerides for {len(ce)} binaries, a median {np.median(ratio):.1f} "
                  f"times as precise as Gaia DR4")
    vi = j("paper/vsx_v1_2026-12-12/summary_independent.json")
    c("century", f"Excluding entries imported from Gaia, {vi['independent_vsx_period']} of the {vi['n']} binaries had a "
                 f"VSX period, which agreed with ours within 0.2\\% for {vi['independent_class_counts']['1']} and was half "
                 f"ours for {vi['class2_indep_total']}")
    c("century", f"Of the {vi['n']} binaries, {vi['no_independent_entry']} had no entry outside Gaia in either SIMBAD or "
                 f"VSX, {vi['no_independent_entry_with_century_period']} of which had century ephemerides")
    c("century", f"In the Gaia model, {vi['equal_eclipses']} of the {vi['n']} binaries had two eclipses of nearly equal "
                 f"depth")
    pub = eb[eb.p_published_d.notna()]
    agree = pub[pub.period_verdict == "agree"]
    c("century", f"For {len(pub)} binaries, SIMBAD listed a period not derived from Gaia")
    c("century", f"For {len(agree)} of these, the plate period agreed within 0.2\\% ({int(np.isfinite(agree.p_century_d).sum())} "
                 f"with century periods)")

    fd = agree.p_century_d.fillna(agree.p_gaia_d) / agree.p_published_d
    fd = np.abs(fd / np.rint(fd).clip(1, 3) - 1)
    e_ = int(np.floor(np.log10(np.median(fd))))
    c("century", f"with a median fractional difference of ${np.median(fd) / 10 ** e_:.0f}\\times10^{{{e_}}}$. The other "
                 f"{len(pub) - len(agree)} are listed in Appendix")
    pv = pub.period_verdict.value_counts()
    c("century", f"The Gaia period was twice the true period for {WORDS[pv['G2']]} stars with two equal eclipses")
    assert pv["G3"] == 1 and pv["G1/2"] == 1
    c("century", f"{words(vi['class2_indep_equal_eclipse_flag']).capitalize()} of these {vi['class2_indep_total']} had two "
                 f"eclipses of nearly equal depth")
    c("century", f"The other {WORDS[vi['class2_indep_total'] - vi['class2_indep_equal_eclipse_flag']]}, among them SY Cen")
    kr = ce[ce.p_published_ref.eq("2004AcA....54..207K")]
    hk = np.rint(kr.p_century_d / kr.p_published_d).clip(1, 3)
    kr = kr[np.abs(kr.p_century_d / kr.p_published_d / hk - 1) < 0.002]
    plit = kr.p_published_d * np.rint(kr.p_century_d / kr.p_published_d)
    kz = (kr.p_century_d - plit) / kr.p_century_err_formal_d
    kscale = np.median(np.abs(kz)) / 0.6745
    closer = int((np.abs(kr.p_century_d - plit) < np.abs(kr.p_gaia_d - plit)).sum())
    c("century", f"Against the {len(kr)} binaries of \\citet{{kreiner2004}}, the century period was closer than the Gaia "
                 f"period for {closer}, and the formal errors were {kscale:.2f} times too small")
    ratio_err = (ce.p_century_err_d / ce.p_century_err_formal_d).median()
    assert abs(ratio_err - kscale) < 0.01, (ratio_err, kscale)
    c("figure 3b", f"Relative error of the century period, scaled by {kscale:.2f} to match the minimum timings")
    c("figure 3b", f"for the {len(ce)} binaries with century ephemerides")
    bt = j("dasch/search/ebtiming_v5_2026-12-08/report.json")["real"]
    bs = pd.read_parquet(HOME / "dasch" / "search" / "ebtiming_v5_2026-12-08" / "stars.parquet")
    bp_ = bs[bs["pass"] == True]
    bn = pd.read_parquet(HOME / "dasch" / "search" / "ebtiming_v5_2026-12-08" / "null.parquet")
    bn = bn[(bn.profile == "box") & bn.dchi2.notna()]
    dmin = np.floor(bp_.dchi2.min() * 10) / 10
    c("century", f"Of the {bt['n_with_dchi2']} stars with at least three eras, including two plate eras, "
                 f"{WORDS[bt['n_pass']]} passed the bend test, compared with {bt['expected_false']:.1f} expected, and all "
                 f"{WORDS[bt['n_pass']]} had $\\Delta\\chi^2\\ge{dmin:.1f}$, where about "
                 f"{(bn.dchi2 >= dmin).mean() * bt['n_with_dchi2']:.1f} would be expected")
    c("century", f"{WORDS[bt['n_pass_robust']].capitalize()} of them kept the sign of their curvature")
    assert int((bp_.n_eras[~bp_.robust.astype(bool)] == 3).sum()) == bt["n_pass"] - bt["n_pass_robust"]

    mn = j("dasch/clean/mira_null_v5_2026-12-16/report.json")
    ex = [mn["sigma"][s_]["expected_false_at_paper_thr"] for s_ in ("0.02", "0.025")]
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from release_v7 import mira
    mi, _, info = mira(None)
    c("abstract", f"{mn['real_passes_at_paper_thr']} Mira-like variables changed period beyond a jitter null "
                  f"({min(ex):.0f}--{max(ex):.0f} expected)")
    c("figure 1a", f"the {n(mn['n_real_both'])} Mira-like variables with both plate eras reliable")
    c("mira", f"({n(mn['sigma']['0.02']['n_null_runs'])} simulations per jitter)")
    c("abstract", f"{int((mi.z_gaia > 2).sum())} of them significantly continued by Gaia DR4")
    c("mira", f"$\\sigma={info['z_gaia_sd']:.4f}$")
    c("mira", f"robust scatter of their rates (${sci(mn['real_rsd'])}$\\,yr$^{{-1}}$) lay between those of the nulls with "
              f"2\\% and 2.5\\% jitter (${sci(mn['sigma']['0.02']['null_rsd'])}$ and "
              f"${sci(mn['sigma']['0.025']['null_rsd'])}$\\,yr$^{{-1}}$")
    s2, s25 = mn["sigma"]["0.02"], mn["sigma"]["0.025"]
    c("mira", f"and {mn['real_passes_at_paper_thr']} stars passed the threshold of ${sci(mn['paper_threshold'])}$\\,yr$^{{-1}}$, "
              f"compared with {s2['expected_false_at_paper_thr']:.1f} expected with 2\\% jitter (90\\% interval "
              f"{s2['expected_false_at_paper_thr_boot90'][0]:.1f}--{s2['expected_false_at_paper_thr_boot90'][1]:.1f}) and "
              f"{s25['expected_false_at_paper_thr']:.0f} ({s25['expected_false_at_paper_thr_boot90'][0]:.0f}--"
              f"{s25['expected_false_at_paper_thr_boot90'][1]:.0f}) with 2.5\\%")
    c("figure 3c", f"Dashed lines mark the threshold of ${sci(mn['paper_threshold'])}$\\,yr$^{{-1}}$, and coloured bars show "
                   f"the {mn['real_passes_at_paper_thr']} stars beyond it")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "search"))
    from mira_rank_v3 import reliable
    ms = pd.read_parquet(HOME / "dasch" / "search" / "mira_v3_2026-12-15" / "stars.parquet")
    mb = ms[(ms.error == "") & ms.mira_like & (ms.sat_frac <= 0.5) & (ms.n_series20 >= 2) & (ms.gaia_rel_err < 0.02)]
    nboth = int((reliable(mb, "early") & reliable(mb, "late")).sum())
    assert nboth == mn["n_real_both"]
    c("mira", f"Of the {n(len(mb))} Mira-like variables, {n(nboth)} had reliable periods in both plate eras")
    zg = mi.z_gaia
    c("mira", f"The Gaia DR4 period lay beyond the late-era period in the direction of the change for {int((zg > 0).sum())} "
              f"of them (Table~\\ref{{tab:mira}}), significantly for {int((zg > 2).sum())}, and on the opposite side for "
              f"{int((zg < 0).sum())}, significantly for {int((zg < -2).sum())}")
    c("figure 3d", f"($z_G>2$, {int((zg > 2).sum())}), lies within two standard deviations of the late-era period "
                   f"({int((zg.abs() <= 2).sum())}) or significantly reverses the change ($z_G<-2$, {int((zg < -2).sum())})")
    c("figure 3e", f"for the {int((zg > 0).sum())} stars whose Gaia period lies beyond the late-era period in the direction "
                   f"of the change. Dark lines mark the {int((zg > 2).sum())} with $z_G>2$")
    zt = mi.p_ztf_d.notna()
    near = zt & ~mi.ztf_alias.fillna(False).astype(bool)
    cont = np.sign(mi.p_ztf_d - mi.p_late_d) == np.sign(mi.dlnp_dt_plates_per_yr)
    g1, g2, g3 = zg > 0, (zg <= 0) & (zg >= -2), zg < -2
    k = lambda g: (int((near & cont & g).sum()), int((near & g).sum()))
    (a1, b1), (a2, b2), (a3, b3) = k(g1), k(g2), k(g3)
    c("mira", f"ZTF periods, available for {int(zt.sum())} of the {len(mi)}, continued the change in {a1} of the {b1} stars "
              f"of the first {int(g1.sum())} with a ZTF period near the Gaia period, compared with {a2} of {b2} and "
              f"{'none' if a3 == 0 else a3} of {b3} among the others")
    nm = mi.set_index("name")
    pd_ = lambda nme, col: f"{nm.loc[nme, col]:.0f}"
    c("mira", f"LX Cyg ({pd_('LX Cyg', 'p_early_d')} to {pd_('LX Cyg', 'p_late_d')} to {pd_('LX Cyg', 'p_gaia_d')}\\,d), W Dra "
              f"({pd_('W Dra', 'p_early_d')} to {pd_('W Dra', 'p_late_d')} to {pd_('W Dra', 'p_gaia_d')}\\,d)")
    v391 = nm.loc["V391 Cyg"]
    blk = dict(x.split(":") for x in v391.block_periods_year_d.split(";"))
    bk = [f"{float(blk[y]):.0f}" for y in ("1930", "1950", "1970", "1990")]
    c("mira", f"whose period decreased from {v391.p_early_d:.0f}\\,d in the early era ({bk[0]}\\,d in its 1930s block) to "
              f"{bk[1]}, {bk[2]} and {bk[3]}\\,d in the following 20-year blocks, {v391.p_gaia_d:.0f}\\,d in Gaia and "
              f"{v391.p_ztf_d:.0f}\\,d in ZTF, a decrease of about {pc(1 - v391.p_ztf_d / float(blk['1930']))}\\%")
    c("mira", f"Its GCVS period of {v391.gcvs_period_d:.0f}\\,d")
    srt = (zg > 2)
    c("mira", f"The {int(srt.sum())} stars with $z_G>2$ include the published period changes")
    gm = j("ml/gallerydata_v5/checks.json")["mira"]
    pr, gr = gm["paper_rate_dd"], gm["gp_rate"]
    c("gp", f"it measured both eras in {pc(gr['eligible_frac'], 1)}\\% of simulations, compared with "
            f"{pc(pr['eligible_frac'], 1)}\\% for the two-era method, and recovered changes of $\\pm10^{{-3}}$\\,yr$^{{-1}}$ "
            f"in {pc((gr['power_+1e-03'] + gr['power_-1e-03']) / 2)}\\%, compared with "
            f"{pc((pr['power_+1e-03'] + pr['power_-1e-03']) / 2, 1)}\\%")
    c("gp", f"(99th percentile ${sci(gr['thr_abs_99'])}$ versus ${sci(pr['thr_abs_99'])}$\\,yr$^{{-1}}$)")
    g3a = sorted([gr["power_+3e-04"], gr["power_-3e-04"]]); p3a = sorted([pr["power_+3e-04"], pr["power_-3e-04"]])
    c("gp", f"in only {pc(g3a[0])}--{pc(g3a[1])}\\% of simulations, compared with {pc(p3a[0])}--{pc(p3a[1])}\\%")
    assert gm["real"]["n_base"] == len(mb) and gm["real"]["n_paper_both_gp_ok"] == nboth
    c("gp", f"For the {n(nboth)} real Miras with both eras reliable, its rates correlated only moderately with the "
            f"two-era rates (Pearson $r={gm['real']['corr_rate_gp_vs_paper_dd']:.2f}$)")
    cr = j("ml/cls_v2/train_v2/report.json")
    cv = j("ml/cls_v2/train_v2/controls_vsx.json")
    gb, cn, ba = cr["gbm"], cr["cnn"], cr["base"]
    c("cls", f"From the {len(cr['features'])} plate features, the LightGBM classifier recovered the Gaia tier with a "
             f"macro-averaged F1 score of {gb['macro_f1']:.2f} and an accuracy of {pc(gb['accuracy'])}\\% under sky-blocked "
             f"cross-validation, compared with {ba['macro_f1']:.2f} and {pc(ba['accuracy'])}\\% for the three-feature "
             f"baseline, and the convolutional network on dm--dt images performed similarly ({cn['macro_f1']:.2f} and "
             f"{pc(cn['accuracy'])}\\%)")
    c("cls", f"Long-period variables were recovered with a recall of {gb['recall']['B']:.2f} and a precision of "
             f"{gb['precision']['B']:.2f}, whereas eclipsing binaries (recall {gb['recall']['A1']:.2f}) and single-dip "
             f"candidates ({gb['recall']['A2']:.2f})")
    ty = cv["called_variable"]["types"]
    assert cv["called_constant"]["in_vsx"] == 0 and cv["called_constant"]["n"] == cv["called_variable"]["n"]
    assert ty == {"E": 2, "L": 1, "SRS:": 1}
    c("cls", f"Of the {cv['called_variable']['n']} controls called variable with a probability above 0.9, "
             f"{WORDS[cv['called_variable']['in_vsx']]} were in VSX (two eclipsing binaries, one irregular and one "
             f"semiregular variable), compared with none of the {cv['called_constant']['n']} controls called most likely "
             f"constant")

    rk = j("dasch/search/mira_v3_2026-12-15/rank_v3.json")
    pw_ = mn["power_2pct"]

    for t_, lab in (("A1", "A1 eclipsing binaries"), ("A2", "A2 single-dip"), ("B", "B long-period"), ("D", "D controls")):
        x = d[t_]
        c("table 1", f"{lab} & {n(x['n_targets'])} & {n(x['n_lc'])} & {n(x['n_usable'])} & {x['exposures'] / 1e6:.1f}\\,M")
    mp_all = pd.read_csv(HOME / "dasch" / "targets" / "tier_d_2026-12-04_map.csv")
    c("methods", f"Each of the {n(len(mp_all))} targets with at least 20 good plate detections was paired with a control")
    c("methods", f"and {n((mp_all.how == 'none').sum())} targets had no control")
    c("methods", f"which stopped at round {n(r['best_iter'])}. We fitted it to {r['n_rows']['train'] / 1e6:.2f} million covered "
                 f"exposures of {n(r['n_stars']['train'])} training-half controls, holding out a further "
                 f"{n(r['n_stars']['val'])} of these stars ({r['n_rows']['val'] / 1e6:.2f} million exposures)")
    assert all(v_ <= 5000 for v_ in r["best_iter_q"].values())
    c("methods", f"The model was evaluated on all {r['n_rows']['test'] / 1e6:.2f} million covered exposures")
    mf = m["masked_fraction"]
    c("methods", f"which removed {pc(mf['target_null_r'], 1)}\\% of the plates from the nulls of the binaries and "
                 f"{pc(mf['test_null_r'], 1)}\\% from those of the controls")
    c("table 2", f"{n(k_['n_target_nulls'])} scans of the binaries and {n(m['n_null_tasks']['masked'] - k_['n_target_nulls'])} "
                 f"of the controls")
    rp0 = j("ml/gallerydata_v5/checks.json")["eb_repro"]["thr_paper"]
    c("methods", f"The thresholds of the first search ($z_b\\ge{rp0[0]:.2f}$ and $z_m\\ge{rp0[1]:.2f}$)")
    lr = j("ml/eb_v2/learn_v2/report.json")
    c("methods", f"from nulls in {n(lr['n_tasks']['train'])} scans of the training-half controls")
    c("methods", f"The median of $|P_\\mathrm{{cent}}-P_\\mathrm{{K}}|/\\sigma_\\mathrm{{cent}}$ was "
                 f"{np.median(np.abs(kz)):.2f}, compared with 0.67 expected for correct Gaussian errors, so every century "
                 f"period and $T_\\mathrm{{min}}$ error was multiplied by {kscale:.2f}")
    tb = j("dasch/search/ebtiming_v5_2026-12-08/report.json")["thr_dchi2_used"]
    c("methods", f"The threshold ($\\Delta\\chi^2={tb:.2f}$) was the 99th percentile")
    c("table 2", f"$\\Delta\\chi^2\\ge{tb:.2f}$ (99th percentile)")
    row = []
    for meth in ("paper", "plate"):
        row.append(f"box 0.3\\,mag: {R(meth, 'box', 0.3, '10-19')}\\%, {R(meth, 'box', 0.3, '20-39')}\\%, "
                   f"{R(meth, 'box', 0.3, '40+')}\\%")
    c("table 2", f"(1\\% combined) & {row[0]}")
    c("table 2", f"rounded 0.3\\,mag: {R('paper', 'cos', 0.3, '10-19')}\\%, {R('paper', 'cos', 0.3, '20-39')}\\%, "
                 f"{R('paper', 'cos', 0.3, '40+')}\\% & {row[1]}; rounded 0.3\\,mag: {R('plate', 'cos', 0.3, '10-19')}\\%, "
                 f"{R('plate', 'cos', 0.3, '20-39')}\\%, {R('plate', 'cos', 0.3, '40+')}\\%")
    c("table 2", f"$\\pm10^{{-3}}$\\,yr$^{{-1}}$: {pc(pw_['-1e-03']['detected_given_both_paper_thr'], 1)}\\% and "
                 f"{pc(pw_['+1e-03']['detected_given_both_paper_thr'], 1)}\\% of runs with both eras reliable; "
                 f"$\\pm3\\times10^{{-4}}$\\,yr$^{{-1}}$: {pc(pw_['-3e-04']['detected_given_both_paper_thr'])}\\% and "
                 f"{pc(pw_['+3e-04']['detected_given_both_paper_thr'])}\\%")
    c("table 2", f"Mira recovery for decreases and increases with 2\\% jitter on the {n(d['D']['n_usable'])} usable controls")
    c("methods", f"As only {rk['n_null_both']} of its simulations had both eras reliable, a second null was simulated twice on "
                 f"each of the {n(d['D']['n_usable'])} usable controls")
    c("methods", f"({n(mn['sigma']['0.02']['n_null_runs'])} simulations per jitter), with periods drawn from the Gaia periods "
                 f"of the {n(len(mb))} Mira-like variables")
    cbc = cr["by_class"]
    c("methods", f"to recover the Gaia tier of {n(cr['n'])} usable stars ({n(cbc['A1'])} eclipsing binaries, "
                 f"{n(cbc['A2'])} single-dip candidates, {n(cbc['B'])} long-period variables and the {n(cbc['D'])} "
                 f"test-half controls). Each star was described by {len(cr['features'])} features")

    sc = j("paper/mira_seed_check_v1_2026-12-15/summary.json")
    c("app B", f"as only {sc['ok20_all_seeds']} of its {sc['n']} passes were reliable in all of ten seeds")
    sp_ = j("paper/mira_spread_compare_v1_2026-12-15/compare.json")
    md_, sd_, q9 = sp_["mad"], sp_["sd"], sp_["q90"]
    assert md_["passes_shared"] == md_["passes"] == md_["passes_rep"]
    c("app B", f"With it, {n(md_['n_both'])} and {n(md_['n_both_rep'])} stars had both eras reliable in the two sets of "
               f"seeds, {n(md_['both_shared'])} of them in both, and all {md_['passes']} passes agreed, whereas the standard "
               f"deviation and the central 90\\% range gave {sd_['n_both']} and {q9['n_both']} such stars, with "
               f"{sd_['passes_shared']} of {sd_['passes']} and {q9['passes_shared']} of {q9['passes']} of their passes agreeing")
    assert sd_["alias_flagged"] == 0 and q9["alias_flagged"] == 1
    c("app B", f"although it flagged {md_['alias_flagged']} of its passes as possible aliases, compared with none and one "
               f"for the other two measures, and the 83 passes include all {sp_['sd20_6dec']['passes']} of the first version")
    c("app B", f"The first null had {rk['n_null_both']} simulations with both eras reliable")
    c("app B", f"{n(s2['n_null_both'])} of {n(s2['n_null_runs'])} simulations had both eras reliable")
    t2_ = s2["thr99_period_weighted"]
    c("app B", f"the 99th percentile was ${t2_ * 1e4:.2f}\\times10^{{-4}}$\\,yr$^{{-1}}$ (90\\% interval "
               f"{s2['thr99_weighted_boot90'][0] * 1e4:.2f}--{s2['thr99_weighted_boot90'][1] * 1e4:.2f})")
    c("app B", f"The threshold of the first null (${mn['paper_threshold'] * 1e4:.2f}\\times10^{{-4}}$\\,yr$^{{-1}}$)")
    assert mn["paper_threshold"] > s2["thr99_weighted_boot90"][1]
    s15, s3 = mn["sigma"]["0.015"], mn["sigma"]["0.03"]
    c("app B", f"the second null expected {s15['expected_false_at_paper_thr']:.1f} false passes among the "
               f"{n(mn['n_real_both'])} stars with 1.5\\% jitter, {s2['expected_false_at_paper_thr']:.1f} (90\\% interval "
               f"{s2['expected_false_at_paper_thr_boot90'][0]:.1f}--{s2['expected_false_at_paper_thr_boot90'][1]:.1f}) with 2\\%, "
               f"{s25['expected_false_at_paper_thr']:.0f} ({s25['expected_false_at_paper_thr_boot90'][0]:.0f}--"
               f"{s25['expected_false_at_paper_thr_boot90'][1]:.0f}) with 2.5\\% and {s3['expected_false_at_paper_thr']:.0f} "
               f"({s3['expected_false_at_paper_thr_boot90'][0]:.0f}--{s3['expected_false_at_paper_thr_boot90'][1]:.0f}) with 3\\%")
    c("app B", f"The robust scatter of the real rates (${mn['real_rsd'] * 1e4:.2f}\\times10^{{-4}}$\\,yr$^{{-1}}$) lay "
               f"between those of the nulls with 2\\% and 2.5\\% jitter ({s2['null_rsd'] * 1e4:.2f} and "
               f"${s25['null_rsd'] * 1e4:.2f}\\times10^{{-4}}$\\,yr$^{{-1}}$), so the expected number of false passes is "
               f"probably between {s2['expected_false_at_paper_thr']:.0f} and {s25['expected_false_at_paper_thr']:.0f}")
    pw = mn["power_2pct"]
    shb = [pw[k_]["share_both"] for k_ in ("-1e-03", "+1e-03")]
    c("app B", f"Injected changes of $\\pm10^{{-3}}$\\,yr$^{{-1}}$ passed in "
               f"{pc(pw['-1e-03']['detected_given_both_paper_thr'], 1)}\\% (decreases) and "
               f"{pc(pw['+1e-03']['detected_given_both_paper_thr'], 1)}\\% (increases) of the simulations in which both eras "
               f"were reliable, which were {pc(min(shb))}--{pc(max(shb))}\\% of all runs, and changes of "
               f"$\\pm3\\times10^{{-4}}$\\,yr$^{{-1}}$ in {pc(pw['-3e-04']['detected_given_both_paper_thr'])}\\% and "
               f"{pc(pw['+3e-04']['detected_given_both_paper_thr'])}\\%")
    ta = mi[zg > 0]
    good = ta[ta.hand_grade.isin(["strong", "moderate"])]
    c("app B", f"Table~\\ref{{tab:mira}} lists the {len(ta)} stars whose Gaia period lies beyond the late-era period in the "
               f"direction of the change, and all {len(good)} of them graded strong or moderate")
    q = lambda nme, col: f"{nm.loc[nme, col]:.0f}"
    c("app B", f"the plates, Gaia and ZTF all showed an increase ({q('BK Ori', 'p_early_d')} to {q('BK Ori', 'p_late_d')} to "
               f"{q('BK Ori', 'p_gaia_d')}\\,d), and an increase for DF Her, where the plates showed a decrease "
               f"({q('DF Her', 'p_early_d')} to {q('DF Her', 'p_late_d')}\\,d) that Gaia ({q('DF Her', 'p_gaia_d')}\\,d) and "
               f"ZTF ({q('DF Her', 'p_ztf_d')}\\,d)")
    assert nm.loc["BK Ori", "p_ztf_d"] > nm.loc["BK Ori", "p_late_d"]
    c("app B", f"our threshold corresponds to a change of about {pc(np.expm1(mn['paper_threshold'] * (mi.year_late - mi.year_early).median()), 1)}"
               f"\\% between era mid-points about {(mi.year_late - mi.year_early).median():.0f} years apart")
    chg = (mi.p_late_d / mi.p_early_d - 1).abs()
    big = chg > 0.12
    assert (zg[big] < 0).all()
    c("app B", f"The changes of {WORDS[int(big.sum())]} passes, all with the Gaia period on the opposite side of the "
               f"late-era period, exceeded 12\\%")
    al4 = ["AW Nor", "IRAS 21062+0058", "BR Pyx", "V728 Oph"]
    c("app B", f"the Gaia period lay within {pc(max(abs(nm.loc[x, 'p_gaia_d'] / nm.loc[x, 'p_early_d'] - 1) for x in al4), 1)}"
               f"\\% of the early-era period")
    sd3 = [abs(nm.loc[x, "p_late_d"] / nm.loc[x, "p_early_d"] - 1) for x in ("V3375 Sgr", "AU Cep", "V422 Vul")]
    c("app B", f"so these are either sudden changes of {pc(min(sd3))}--{pc(max(sd3))}\\% or aliases in the early era")
    c("app B", f"For V3375 Sgr, GCVS gave {q('V3375 Sgr', 'gcvs_period_d')}\\,d")
    bo = pd.read_parquet(HOME / "dasch" / "search" / "mira_v3_2026-12-15" / "blocks.parquet")
    bo = bo[(bo.kind == "over") & (bo.mid_year < 1953)]
    sid_ = lambda nme: "gdr4_" + str(int(mi.loc[mi.name == nme, "gaia_dr4_source_id"].iloc[0]))
    spr = [bo[bo.id == sid_(x)].period.max() / bo[bo.id == sid_(x)].period.min() - 1 for x in ("V437 Ara", "V673 Ara", "YY Tau")]
    c("app B", f"the blocks within the early era disagreed by {pc(min(spr))}--{pc(max(spr))}\\%")
    gv = pd.read_csv(P / "gcvs_mira_v3local_2026-12-15" / "gcvs_mira.csv")
    gs = j("paper/gcvs_mira_v3local_2026-12-15/gcvs_stats.json")["all"]
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import gcvs_stats as gst
    rf_ = gst.load_refs()
    gv["ref1"] = gv.gcvs_refs.astype(str).str.split().str[0].str.zfill(5)
    gv["yr"] = gv.ref1.map(lambda r: rf_.get(r, "")).str.extract(r"\b((?:18|19|20)\d\d)\b")[0].astype(float)
    gv["harv"] = gv.ref1.map(lambda r: bool(gst.HARVARD.search(rf_.get(r, ""))))
    early = gv[gv.gcvs_period_d.notna() & (gv.yr < 1960)]
    agree = early[early.gcvs_vs_early.abs() <= 0.02]
    assert len(early) == gs["early_ref"] and int(gv.gcvs_period_d.notna().sum()) == gs["gcvs_period"]
    c("app B", f"GCVS listed periods for {int(gv.gcvs_period_d.notna().sum())} of the {len(gv)} stars, {len(early)} of them "
               f"from studies published before 1960. {words(len(agree)).capitalize()} of these {len(early)} agreed with our "
               f"early-era period within 2\\%, {WORDS[int(agree.harv.sum())]} of them measured on the Harvard plates")
    c("app B", f"Of the other {WORDS[len(early) - len(agree)]}, the period of {q('V373 Cyg', 'gcvs_period_d')}\\,d for V373 Cyg "
               f"from \\citet{{belyawsky1934}} was {pc(nm.loc['V373 Cyg', 'gcvs_period_d'] / nm.loc['V373 Cyg', 'p_early_d'] - 1, 2)}"
               f"\\% longer than our early-era value (mean epoch {nm.loc['V373 Cyg', 'year_early']:.1f})")
    yy = dict(x.split(":") for x in nm.loc["YY Tau", "block_periods_year_d"].split(";"))
    c("app B", f"YY Tau at {q('YY Tau', 'gcvs_period_d')}\\,d, half the period of its 1930s block "
               f"({float(yy['1930']):.0f}\\,d), and DT And, which it classes as semiregular, at "
               f"{pc(1 - nm.loc['DT And', 'gcvs_period_d'] / nm.loc['DT And', 'p_early_d'])}\\% less")
    rel_ = lambda x: pc(1 - nm.loc[x, "gcvs_period_d"] / nm.loc[x, "p_early_d"])
    c("app B", f"For BH Vul, GCVS gave {q('BH Vul', 'gcvs_period_d')}\\,d from the Harvard plates")
    c("app B", f"the GCVS periods of TY Lup and GS Cyg were {rel_('TY Lup')}\\% and {rel_('GS Cyg')}\\% shorter than our "
               f"early-era periods")
    c("app B", f"GCVS gave {q('V391 Cyg', 'gcvs_period_d')}\\,d for V391 Cyg~\\citep{{belyawsky1937}} and "
               f"{q('ES Del', 'gcvs_period_d')}\\,d for ES Del~\\citep{{huth1957}}, {rel_('V391 Cyg')}\\% and "
               f"{rel_('ES Del')}\\% shorter than our early-era periods")
    vl = pd.read_csv(P / "gallerydata_v5_2026-12-16" / "v391_ls.csv")
    vc = pd.read_csv(P / "gallerydata_v5_2026-12-16" / "v391_lc.csv")
    ndet = int(((vc.kind == "det") & (vc.year >= 1925) & (vc.year < 1953)).sum())
    c("app B", f"with the highest peak, from {ndet} detections, at {vl.period_d[vl.power.idxmax()]:.0f}\\,d")

    c("discussion", f"for {n(tt['n_targets'])} variables, with {n(d['D']['n_targets'])} constant stars as controls")
    c("discussion", f"with a median AUROC of {f(w['ml']['median_auc'], 2)}, compared with "
                    f"{f(w['v3_table']['median_auc'], 2)} for tabulated rates")
    c("discussion", f"the fade search flagged {int(rcb.pass_bp.sum())} of the {len(rcb)} known R CrB stars among the "
                    f"single-dip candidates rather than {WORDS[int(rcb.pass_paper.sum())]}")
    c("discussion", f"it found about as many eclipses as the fixed rates ({k_['plate']['n_pass_tc']} versus "
                    f"{k_['paper']['n_pass_tc']})")
    c("discussion", f"raised the median within-star AUROC from {f(w['v3_table']['median_auc'], 2)} to "
                    f"{f(w['ml']['median_auc'], 2)} and reduced the share of magnitude offsets beyond 3$\\sigma$ from "
                    f"{pc(ck['mag_gt3_dasch'], 1)}\\% to {pc(ck['mag_gt3_ml'], 1)}\\%")
    c("discussion", f"The {(g.pass_plate & ~g.pass_v1).sum()} binaries added at thresholds set on constant stars are "
                    f"therefore candidates rather than detections, and {int(tc[tc.id.isin(g.id[g.pass_plate & ~g.pass_v1])].pass_plate_tc.sum())} "
                    f"of them passed the target-calibrated thresholds")
    c("discussion", f"made the median relative period error {np.median(ratio):.1f} times smaller than that of Gaia")
    sec100 = np.median(rel_c) * 100 * 86400
    c("discussion", f"the median relative error of ${sci(np.median(rel_c))}$ corresponds to about "
                    f"{round(sec100, -1):.0f}\\,s")
    c("discussion", f"For the {vi['no_independent_entry_with_century_period']} binaries with no entry outside Gaia in "
                    f"SIMBAD or VSX, the century period is the first period")
    c("discussion", f"the Gaia period is doubled for {words(vi['class2_indep_equal_eclipse_flag'])} of the "
                    f"{vi['equal_eclipses']} binaries whose eclipses are equal in the Gaia model")
    c("discussion", f"The {mn['real_passes_at_paper_thr']} stars that passed exceed the {min(ex):.0f} to {max(ex):.0f} "
                    f"expected by chance with jitter of 2--2.5\\%")
    c("discussion", f"significantly continued the change in only {int((zg > 2).sum())} of them and significantly reversed "
                    f"it in {int((zg < -2).sum())}")
    c("discussion", f"The {int((zg > 2).sum())} continuing stars include four published changes and five new ones")
    assert int((mi.loc[zg > 2, "literature"] == "N").sum()) >= 5
    c("discussion", f"whose period decreased by about {pc(1 - v391.p_ztf_d / float(blk['1930']))}\\% over 90 years")
    c("discussion", f"red long-period variables lacked APASS matches more often than the binaries ({pc(nolc['B'], 1)}\\% "
                    f"versus {pc(nolc['A1'], 1)}\\%)")
    c("discussion", f"the model did not absorb the eclipses of the {ck['leak_n_stars']} binaries")
    c("discussion", f"so the {(g.pass_plate & ~g.pass_v1).sum()} binaries added by the plate model have candidate "
                    f"detections but no era timing yet, and the error scaling rests on {len(kr)} binaries")
    c("discussion", f"which the {int((zg < -2).sum())} significant reversals by Gaia suggest")
    c("conclusions", f"flagged {int(rcb.pass_bp.sum())} of the {len(rcb)} known R CrB stars among the single-dip candidates")
    c("conclusions", f"The plate detections gave century ephemerides for {len(ce)} eclipsing binaries, a median "
                     f"{np.median(ratio):.1f} times as precise as the Gaia DR4 periods, and {mn['real_passes_at_paper_thr']} "
                     f"Mira-like variables whose periods changed between plate eras, {int((zg > 2).sum())} of which Gaia DR4 "
                     f"significantly continued")


def equal_far():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ml"))
    import zlib
    from ml_eb_var_eval import frame
    od = ML / "eb_v2"
    t = pd.read_parquet(od / "tasks.parquet")
    v = pd.concat([pd.read_parquet(x) for x in sorted((od / "var_v1").glob("part_*.parquet"))])
    v = t.merge(v[v.error.fillna("") == ""], on="task")
    tid = v[v.set == "target"].id.unique()
    half = {i: ("DEV" if zlib.crc32((i + "|selfnull").encode()) % 2 == 0 else "EVAL") for i in tid}
    lam = np.linspace(0.8, 4, 641)
    out = {}
    for nm, ps, fs, ks in (("P0", "P0", "F0", ("bp", "mp")), ("F0", "P0", "F0", ("b", "m")),
                           ("FS", "P0", "FS", ("b", "m"))):
        e = frame(v, ps, fs)
        test = e[(e.set == "test") & (e.depth == 0)]
        thr = [float(np.nanquantile(test[f"zz_{k}"].where(test[f"ns_{k}"] >= 2, -np.inf), 0.995)) for k in ks]

        def lm(D):
            a = [np.where((D[f"ns_{k}"] >= 2) & np.isfinite(D[f"zz_{k}"]), D[f"zz_{k}"] / tk, 0) for k, tk in zip(ks, thr)]
            return np.maximum(a[0], a[1])
        for h in ("ALL", "EVAL"):
            ids = set(tid) if h == "ALL" else {i for i, x in half.items() if x == h}
            lt = lm(e[(e.set == "target_null_r") & e.id.isin(ids)])
            lp = lm(e[(e.set == "target") & e.id.isin(ids)])
            far = np.array([(lt >= L).mean() for L in lam])
            for goal in (0.005, 0.01):
                i = np.nonzero(far <= goal)[0][0]
                out[(nm, h, goal)] = int((lp >= lam[i]).sum())
    return out


def table_rows(tab):
    out = []
    for ln in tab.splitlines():
        if " & " in ln and not ln.startswith("\\"):
            out.append(ln)
    return out


def table_checks(c):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from make_tables import pe
    eb = pd.read_csv(P / "release_v7a_2026-12-15" / "eb_century_ephemerides.csv").set_index("gaia_dr4_source_id")
    cat = pd.read_parquet(P / "eb_catalogue_v3_2026-12-11" / "catalogue.parquet")
    cat = cat.set_index(cat.id.str.replace("gdr4_", "", regex=False).astype(np.int64))
    for ln in table_rows((MS / "tab_eb.tex").read_text()):
        sid = int(ln.split(" & ")[0])
        r = eb.loc[sid]
        cells = [f"{r.g_mag:.2f}", pe(r.p_gaia_d, r.p_gaia_err_d), pe(r.p_century_d, r.p_century_err_d),
                 pe(r.tmin_hjd_bjd - 2400000, r.tmin_err_d), r.eras,
                 f"{cat.loc[sid, 'year_first']:.0f}--{cat.loc[sid, 'year_last']:.0f}"]
        c.row("table 3", f"row {sid}", cells, ln, [2, 3, 4, 5, 6, 7])
    cand = pd.read_csv(HOME / "dasch" / "search" / "mira_v3_2026-12-15" / "candidates_v3.csv")
    cand["sid"] = cand.id.str.replace("gdr4_", "", regex=False).astype(np.int64)
    cand = cand.set_index("sid")
    from release_v7 import mira
    mi = mira(None)[0].set_index("gaia_dr4_source_id")
    gpos = pd.read_parquet(HOME / "gaia_dr4" / "tier_b_pos_2026-12-02.parquet").set_index("source_id")
    for ln in table_rows((MS / "tab_mira.tex").read_text()):
        sid = int(ln.split(" & ")[2])
        r, m_ = cand.loc[sid], mi.loc[sid]
        pz = (f"{m_.p_ztf_d:.0f}" + ("$^a$" if m_.ztf_alias is True else "")) if np.isfinite(m_.p_ztf_d) else "\\nodata"
        rob = "" if m_.plate_series_robust else "$^\\dagger$"
        cells = [f"{gpos.loc[sid, 'phot_g_mean_mag']:.1f}", pe(r.P_early, r.boot_early), pe(r.P_late, r.boot_late),
                 pe(r.p_gaia, r.p_gaia * r.gaia_rel_err), pz, f"${r.rate_dd * 1e3:+.2f}${rob}"]
        c.row("table 4", f"row {sid}", cells, ln, [3, 4, 5, 6, 7, 8])
    pp = pd.read_csv(P / "eb_period_check_v4_2026-12-12" / "periods.csv").set_index("source_id")
    for ln in table_rows((MS / "tab_eb_alias.tex").read_text()):
        sid = int(ln.split(" & ")[1])
        r = pp.loc[sid]
        dd = f"{r.sec_depth / r.depth:.2f}" if np.isfinite(r.sec_depth) else "\\nodata"
        cells = [f"{r.P:.4f}", f"{r.P_lit:.4f}", f"{r.ratio:.3f}", dd]
        c.row("table 5", f"row {sid}", cells, ln, [2, 3, 4, 5])


def coverage(tex, spans):
    body = tex
    skip = [(mm.start(), mm.end()) for mm in re.finditer(r"\\(?:cite[pt]?|ref|label|citealt|citeyear)\{[^}]*\}|"
                                                         r"\\(?:includegraphics|IfFileExists)[^}]*\}|"
                                                         r"\\(?:sub)*section\{[^}]*\}", body)]
    out = []
    for mm in re.finditer(r"(?<![A-Za-z_\\])\d[\d,]*(?:\.\d+)?", body):
        a, b = mm.span()
        if any(s0 <= a < s1 for s0, s1 in skip):
            continue
        cov = any(s0 <= a < s1 for s0, s1 in spans)
        line = body.count("\n", 0, a) + 1
        ctx = body[max(0, a - 50):b + 30].replace("\n", " ")
        out.append((line, mm.group(), cov, ctx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tc-tag", default="v1")
    ap.add_argument("--out", default="", help="report path (default manuscript/paper_2026-12/number_check_<tag>.md)")
    a = ap.parse_args()
    fo = pathlib.Path(a.out) if a.out else MS / f"number_check_{a.tag}.md"
    if fo.exists():
        sys.exit(f"{fo} exists")
    tex = (MS / "main.tex").read_text()
    tex = tex[:tex.find("\\begin{thebibliography}")] if "\\begin{thebibliography}" in tex else tex
    nmain = tex.count("\n") + 1
    for t in sorted(MS.glob("tab_*.tex")):
        tex += "\n" + t.read_text()
    c = Checker(tex)
    checks(c, a.tc_tag)
    table_checks(c)
    cov = coverage(tex, c.spans)
    nfail = sum(not ok for _, ok, _, _ in c.rows)
    lines = [f"# Number check of main.tex ({a.tag})", "",
             f"Built by `code/paper/number_check.py`. {len(c.rows)} checks, {len(c.rows) - nfail} pass, {nfail} fail. "
             f"Of {len(cov)} numbers in the prose and tables, {sum(x[2] for x in cov)} lie inside a checked phrase.",
             "", "## Checks", "", "| Section | Result | Phrase rebuilt from the outputs |", "|---|---|---|"]
    for sec, ok, phrase, note in c.rows:
        ph = phrase.replace("|", "\\|")
        lines.append(f"| {sec} | {'pass' if ok else '**FAIL**'} | {ph}{' (' + note + ')' if note else ''} |")
    secs = [(tex.count("\n", 0, mm.start()) + 1, mm.group(1)) for mm in re.finditer(r"\\section\{([^}]*)\}", tex)]
    secs = [(1, "Front matter and abstract")] + secs + [(nmain + 1, "Table files (tab_*.tex)")]
    cnt = {}
    for line, _, ok, _ in cov:
        if not ok:
            nm_ = [t for l0, t in secs if l0 <= line][-1]
            cnt[nm_] = cnt.get(nm_, 0) + 1
    lines += ["", "## Uncovered numbers by section", "",
              "Most uncovered numbers are design parameters (cuts, windows, grid steps, software versions), catalogue "
              "identifiers and star names, citation years, figure layout values, and literature values. Derived numbers "
              "that are not yet rebuilt are listed in the session notes (`code/ml/ml_fix_results_2026-12-16.md`).", "",
              "| Section | Uncovered |", "|---|---|"] + [f"| {k} | {v} |" for k, v in cnt.items()]
    lines += ["", "## Numbers not covered by a check", "", "| Line | Number | Context |", "|---|---|---|"]
    for line, num, ok, ctx in cov:
        if not ok:
            lines.append(f"| {line} | {num} | {ctx.replace('|', ' ')} |")
    fo.write_text("\n".join(lines) + "\n")
    for sec, ok, phrase, _ in c.rows:
        if not ok:
            print(f"FAIL [{sec}] {phrase}")
    print(f"{len(c.rows)} checks, {nfail} failed; {sum(x[2] for x in cov)} of {len(cov)} numbers covered -> {fo}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
