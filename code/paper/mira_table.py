import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eb_catalogue import BATCH, R_MATCH, VAR_OTYPES, tap, vot
from make_tables import pe
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "search"))
from mira_rank_v2 import reliable, rsd

HOME = pathlib.Path.home() / "r1-gaia-data"
M = HOME / "dasch" / "search" / "mira_v2_2026-12-06"
OUT = HOME / "paper"
MS = pathlib.Path(__file__).resolve().parents[2] / "manuscript" / "paper_2026-12"

GRADE = {1: "strong", 2: "strong", 5: "strong", 10: "strong", 11: "strong",
         6: "moderate", 7: "moderate", 9: "moderate", 12: "moderate", 18: "moderate",
         8: "weak", 13: "weak", 14: "weak", 15: "weak", 16: "weak", 17: "weak",
         3: "known", 4: "known"}
LIT = {1: ("N", ""),
       2: ("K", "T05: one of the eight most significant; MB23 Table 1 continuous change 11.8%; Nagel 1986 JAVSO 15, 48"),
       3: ("K", "T05 most significant; MB23 Table 1 sudden change 22.6%; Uttenthaler et al. 2011; IBVS 5367"),
       4: ("K", "T05 most significant; MB23 Table 1 continuous change 14.9%; Uttenthaler et al. 2011"),
       5: ("N", ""),
       6: ("O", "T05: -1.29 +- 0.36e-3 per yr (decrease); MB23: 4.0%, below its 5% cut; BAV Rundbrief 50, 48 (2001)"),
       7: ("N", ""),
       8: ("O", "T05: +1.69 +- 0.46e-3 per yr (increase); not in MB23; Karlsson period table: 325-343 d, meandering"),
       9: ("N", ""), 10: ("N", ""),
       11: ("K", "Karlsson maxima database (222 to 210 d since 1897); not in T05 or MB23"),
       12: ("N", ""),
       13: ("N", "not in Karlsson's period tables"),
       14: ("N", "not in Karlsson's period tables"),
       15: ("N", "MB23: 2.2%, below its 5% cut; not in T05's significant list; Karlsson period table: 264-275 d, "
                 "no trend"),
       16: ("K", "T05: -0.49 +- 0.14e-3 per yr; MB23 Table 1 continuous change 6.4% (their one new case)"),
       17: ("N", "not in Karlsson's period tables"),
       18: ("N", ""),
       26: ("K", "Mitt. Veraend. Sterne 9, 8 (1981): period change of UZ Cam"),
       29: ("N", "MB23: 1.7%, below its 5% cut; Karlsson period table: 400-414 d, no trend"),
       34: ("N", "MB23: 1.9%, below its 5% cut; Karlsson period table: 367-379 d, no trend"),
       39: ("K", "IBVS 5208 (2001): period change of ES Del; MB23: 4.3%"),
       40: ("K", "T05: +1.41 +- 0.43e-3 per yr (increase); MB23 Table 1 meandering 5.8%")}
RANK_V2_ID = [
    "gdr4_2134785804823841536",
    "gdr4_3348064347406026880",
    "gdr4_1976303298319464576",
    "gdr4_2161655188947776000",
    "gdr4_1863235466757446528",
    "gdr4_3334240325146930688",
    "gdr4_3289368327904361088",
    "gdr4_4527733052908385664",
    "gdr4_417262468018321280",
    "gdr4_962485506560815104",
    "gdr4_1298962972632545792",
    "gdr4_6729613316409633152",
    "gdr4_5794752425315696384",
    "gdr4_5914602388213458560",
    "gdr4_2249345776748595072",
    "gdr4_901755669723704576",
    "gdr4_5816194242105184384",
    "gdr4_5416944355813243648",
    "gdr4_5362773032825727616",
    "gdr4_2867412942399525120",
    "gdr4_175942068269031680",
    "gdr4_3006792808775004800",
    "gdr4_5846822959570616064",
    "gdr4_4361854887585162496",
    "gdr4_5298871787843776000",
    "gdr4_1721811814412038528",
    "gdr4_355128069498473728",
    "gdr4_5800834442603098368",
    "gdr4_2578810965676519680",
    "gdr4_403335366543605248",
    "gdr4_6779654500063389440",
    "gdr4_2227336337104153856",
    "gdr4_5872874616260313472",
    "gdr4_3305666697999889152",
    "gdr4_479921058702413696",
    "gdr4_5814891939293086208",
    "gdr4_5276002289575550464",
    "gdr4_4792168760479803648",
    "gdr4_1813946559495575552",
    "gdr4_1955017440392683264",
    "gdr4_3511759775984460928",
    "gdr4_5914617987528230912",
    "gdr4_4724559172011714048",
    "gdr4_5412505627376974080",
    "gdr4_5831108258361594368",
    "gdr4_5847620414744213504"]
NAME = {12: "ASAS J183952-3913.1"}
GRADE_ID = {"gdr4_575692124956378112": "weak", "gdr4_1840459839288499968": "alias",
            "gdr4_1927600877433929600": "weak", "gdr4_4330435174590291200": "strong",
            "gdr4_562424459878762240": "moderate", "gdr4_4344456761043474944": "moderate",
            "gdr4_1899889954600103040": "strong", "gdr4_5906467995025321600": "weak",
            "gdr4_1335747786974436864": "moderate", "gdr4_2066946968188491264": "weak"}
LIT_ID = {"gdr4_1335747786974436864": ("K", "Karlsson period table: 187 d (1890s) to 180 d (2010s); not in T05 or MB23"),
          "gdr4_1814004558732861440": ("K", "T05: -0.43 +- 0.10e-3 per yr (4.1 sigma, decrease); MB23: 3.7%, below its 5% "
                                            "cut; Karlsson period table: 536 d (1890-1930) to 519-527 d (1970-2022)"),
          "gdr4_189425070122911616": ("N", "MB23: 3.7%, below its 5% cut; Karlsson period table: 466 d, 478 d in "
                                           "1980-1990, 464-468 d after 1998 (meandering)"),
          "gdr4_4242378105832686976": ("N", "T05: -0.23 +- 0.09e-3 per yr (2.4 sigma, below their 3 sigma cut); MB23: "
                                            "2.9%; Karlsson period table: 339-351 d, no trend")}
NEW_15DEC = [
    "gdr4_575692124956378112", "gdr4_1840459839288499968", "gdr4_1927600877433929600", "gdr4_4330435174590291200",
    "gdr4_562424459878762240", "gdr4_4344456761043474944", "gdr4_1899889954600103040", "gdr4_5906467995025321600",
    "gdr4_1335747786974436864", "gdr4_2066946968188491264", "gdr4_6734040847899597952", "gdr4_5916950287907424640",
    "gdr4_539340247617856128", "gdr4_5929641095940988032", "gdr4_1844912723940543232", "gdr4_341813980116646144",
    "gdr4_3390870053059822464", "gdr4_2292204533841486848", "gdr4_4244457351028103424", "gdr4_420598798617089536",
    "gdr4_6098400050436389632", "gdr4_189425070122911616", "gdr4_3956584281791533056", "gdr4_1934624385914850048",
    "gdr4_5246215969834860416", "gdr4_4086649635439979008", "gdr4_5833123590124162560", "gdr4_2690676893594833664",
    "gdr4_5635623783919118720", "gdr4_4358346002380701056", "gdr4_5925762186426399104", "gdr4_4290835232542862976",
    "gdr4_4242378105832686976", "gdr4_1850314762009079552", "gdr4_5730913989929790464", "gdr4_1742743698306049152",
    "gdr4_1814004558732861440"]
GAIA_EPOCH = 2017.4
PC_TITLE = re.compile(r"period", re.I)
PC_WORD = re.compile(r"chang|evolv|evolution|increas|decreas|variation|O-C|instabilit", re.I)


def simbad(cat):
    dt = 2000.0 - 2017.5
    dec2000 = cat.dec + cat.pmdec.fillna(0) * dt / 3.6e6
    ra2000 = cat.ra + cat.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(cat.dec))
    up = pd.DataFrame({"k": np.arange(len(cat), dtype=np.int64), "ra": ra2000.values, "dec": dec2000.values})
    key = dict(enumerate(cat.id.astype(str)))
    q = f"""SELECT u.k, b.oid, b.main_id, b.otype,
        DISTANCE(POINT('ICRS', u.ra, u.dec), POINT('ICRS', b.ra, b.dec)) * 3600 AS sep
        FROM TAP_UPLOAD.t AS u JOIN basic AS b
        ON 1 = CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', u.ra, u.dec, {R_MATCH / 3600}))"""
    m = pd.concat([tap(q, vot(up.iloc[i:i + BATCH])) for i in range(0, len(up), BATCH)], ignore_index=True)
    m["id"] = m.k.astype(int).map(key)
    for c in ("main_id", "otype"):
        m[c] = m[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    n5 = m.groupby("id").size().rename("n_simbad_5as")
    best = m.sort_values("sep").drop_duplicates("id").set_index("id")
    oids = pd.DataFrame({"oid": best.oid.astype(np.int64).unique()})
    chunks = [oids.iloc[i:i + BATCH] for i in range(0, len(oids), BATCH)]
    ids = pd.concat([tap("SELECT u.oid, i.id FROM TAP_UPLOAD.t AS u JOIN ident AS i ON i.oidref = u.oid", vot(o))
                     for o in chunks], ignore_index=True)
    var = pd.concat([tap("""SELECT u.oid, v.vartyp, v.period, v.vmax, v.vmin, v.bibcode FROM TAP_UPLOAD.t AS u
                 JOIN mesVar AS v ON v.oidref = u.oid""", vot(o)) for o in chunks], ignore_index=True)
    refs = pd.concat([tap("""SELECT u.oid, r.bibcode, r."year", r.title FROM TAP_UPLOAD.t AS u
                 JOIN has_ref AS h ON h.oidref = u.oid JOIN ref AS r ON r.oidbib = h.oidbibref""", vot(o))
                      for o in chunks], ignore_index=True)
    ids["id"] = ids["id"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    for c in ("vartyp", "bibcode"):
        var[c] = var[c].astype(str).str.strip()
    for c in ("bibcode", "title"):
        refs[c] = refs[c].astype(str).str.strip()
    return best, n5, ids, var, refs


def display_name(main_id, lst):
    if main_id.startswith("V* "):
        return main_id[3:]
    for pre in ("ASAS ", "ASASSN-V ", "NSV ", "IRAS ", "TYC ", "HD "):
        x = next((v for v in lst if v.startswith(pre)), "")
        if x:
            return x
    return main_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--search-tag", default="v2_2026-12-06", help="Mira search folder mira_<tag> (mira_rank_v3 run)")
    a = ap.parse_args()
    global M
    M = HOME / "dasch" / "search" / f"mira_{a.search_tag}"
    thr = json.loads((M / "rank_v3.json").read_text())["threshold_abs_rate_dd"]
    od = OUT / f"mira_table_{a.tag}"
    tex = MS / "tab_mira.tex"
    if od.exists() or tex.exists():
        sys.exit("outputs exist; they are never overwritten")

    c = pd.read_csv(M / "candidates_v3.csv")
    c = c[c.tier.isin(["A", "B", "C"])].copy()
    xy = pd.read_csv(M / "tierABC_coords.csv")[["id", "ra", "dec"]]
    ser = pd.read_csv(M / "triage_series.csv")[["id", "robust", "n_series_dropped", "min_ratio"]]
    ztf = pd.read_csv(M / "triage_ztf.csv")[["id", "P_ztf", "Y_ztf", "n_ztf", "band", "ztf_continues"]].set_index("id")
    for f in sorted(M.glob("triage_ztf_refetch_*.csv")):
        rf = pd.read_csv(f).set_index("id")
        rf = rf[rf.n_ztf > 0]
        ztf.loc[rf.index, ["P_ztf", "Y_ztf", "n_ztf", "band", "ztf_continues"]] = rf[["P_ztf", "Y_ztf", "n_ztf", "band", "ztf_continues"]].values
        print(f"ZTF refetch {f.name}: {len(rf)} stars overlaid")
    ztf = ztf.reset_index()
    st = pd.read_parquet(M / "stars.parquet")
    b = st[(st.error == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2) & (st.gaia_rel_err < 0.02)].copy()
    b = b[reliable(b, "early") & reliable(b, "late")]
    g_all = np.log(b.p_gaia / b.P_late)
    non = g_all[~b.id.isin(set(c.id))]
    g_med, g_sd = float(non.median()), float(rsd(non))
    print(f"Gaia step: {len(non)} non-passing stars, median {g_med:.5f}, robust SD {g_sd:.5f}")
    bl = pd.read_parquet(M / "blocks.parquet")
    pos = pd.read_parquet(HOME / "gaia_dr4" / "tier_b_pos_2026-12-02.parquet")
    pos["id"] = "gdr4_" + pos.source_id.astype(str)
    c = (c.merge(xy, on="id", how="left").merge(ser, on="id", how="left").merge(ztf, on="id", how="left")
         .merge(pos[["id", "source_id", "pmra", "pmdec", "phot_g_mean_mag"]], on="id", how="left"))
    assert c.ra.notna().all() and c.source_id.notna().all(), "missing coordinates or Gaia ids"
    c["P_ztf"] = np.where(c.n_ztf.fillna(0) > 0, c.P_ztf, np.nan)
    c["p_gaia_err"] = c.p_gaia * c.gaia_rel_err
    c["z_gaia"] = np.sign(c.rate_dd) * (np.log(c.p_gaia / c.P_late) - g_med) / g_sd
    c["ztf_alias"] = c.P_ztf.notna() & (np.abs(np.log(c.P_ztf / c.p_gaia)) > 0.1)
    c["dlnP_dt_gaia"] = (c.p_gaia - c.P_late) / ((c.p_gaia + c.P_late) / 2) / (GAIA_EPOCH - c.Y_late)
    ind = bl[bl.kind == "indep"].sort_values("mid_year")
    blk = ind.groupby("id").apply(lambda g: ";".join(f"{y:.0f}:{p:.1f}" for y, p in zip(g.mid_year, g.period)),
                                  include_groups=False).rename("block_periods")
    c = c.merge(blk, left_on="id", right_index=True, how="left")
    rank_v2 = {x: i + 1 for i, x in enumerate(RANK_V2_ID)}
    c["rank_v2"] = c.id.map(rank_v2)
    c["grade"] = c.rank_v2.map(GRADE).fillna(c.id.map(GRADE_ID)).fillna("")
    lit = [LIT.get(r, ("N", "")) if pd.notna(r) else LIT_ID.get(i, ("N", "")) if i in NEW_15DEC else ("", "not checked yet")
           for r, i in zip(c.rank_v2, c.id)]
    c["lit_6dec"], c["lit_6dec_note"] = [x[0] for x in lit], [x[1] for x in lit]
    for r in c.itertuples():
        if pd.isna(r.rank_v2) and r.id not in NEW_15DEC:
            print(f"WARNING: {r.id} (tier {r.tier}, rank {r.rank}) is new: literature not checked")
        elif r.tier == "A" and not r.grade:
            print(f"WARNING: {r.id} (tier A, rank {r.rank}, was {int(r.rank_v2)}) has no grade by eye")

    od.mkdir(parents=True)
    best, n5, ids, var, refs = simbad(c)
    ids.to_csv(od / "simbad_ids.csv", index=False)
    var.to_csv(od / "simbad_var.csv", index=False)
    refs.to_csv(od / "simbad_refs.csv", index=False)
    c = c.merge(best[["oid", "main_id", "otype", "sep"]].rename(columns={"sep": "simbad_sep"}),
                left_on="id", right_index=True, how="left").merge(n5, left_on="id", right_index=True, how="left")
    c["name"] = [NAME.get(r.rank_v2) or (display_name(r.main_id, ids.loc[ids.oid == r.oid, "id"].tolist())
                                      if pd.notna(r.oid) else "") for r in c.itertuples()]
    vp = var[var.period > 0].groupby("oid").agg(simbad_periods=("period", lambda v: ";".join(f"{x:.6g}" for x in v)),
                                                simbad_period_refs=("bibcode", ";".join))
    c = c.merge(vp, left_on="oid", right_index=True, how="left")
    refs["pc"] = refs.title.str.contains(PC_TITLE) & refs.title.str.contains(PC_WORD)
    nref = refs.groupby("oid").size().rename("simbad_n_refs")
    pcr = refs[refs.pc].groupby("oid").bibcode.agg(";".join).rename("simbad_period_change_refs")
    c = c.merge(nref, left_on="oid", right_index=True, how="left").merge(pcr, left_on="oid", right_index=True,
                                                                         how="left")

    out = pd.DataFrame({
        "rank": c["rank"], "rank_6dec": c.rank_v2.astype("Int64"), "tier": c.tier, "gaia_dr4_source_id": c.source_id.astype(np.int64), "name": c.name,
        "ra_deg": c.ra.round(6), "dec_deg": c.dec.round(6), "g_mag": c.phot_g_mean_mag.round(2),
        "gaia_g_half_amplitude_mag": c.amp_g_main.round(2), "chemical_type": c.chemical_type,
        "p_early_d": c.P_early.round(2), "p_early_err_d": c.boot_early.round(2), "year_early": c.Y_early.round(1),
        "p_late_d": c.P_late.round(2), "p_late_err_d": c.boot_late.round(2), "year_late": c.Y_late.round(1),
        "p_gaia_d": c.p_gaia.round(2), "p_gaia_err_d": c.p_gaia_err.round(2),
        "p_ztf_d": c.P_ztf.round(1), "year_ztf": c.Y_ztf.round(1),
        "dlnp_dt_plates_per_yr": c.rate_dd.round(6), "z_gaia": c.z_gaia.round(2), "ztf_alias": c.ztf_alias, "dlnp_dt_late_to_gaia_per_yr": c.dlnP_dt_gaia.round(6),
        "block_periods_year_d": c.block_periods, "plate_series_robust": c.robust, "plate_amplitude_mag":
        c.plate_amp.round(2), "hand_grade": c.grade, "literature": c.lit_6dec, "literature_note": c.lit_6dec_note,
        "simbad_main_id": c.main_id, "simbad_otype": c.otype, "simbad_periods_d": c.simbad_periods,
        "simbad_period_refs": c.simbad_period_refs, "simbad_n_refs": c.simbad_n_refs,
        "simbad_period_change_refs": c.simbad_period_change_refs})
    out = out.sort_values("rank")
    out.to_csv(od / "mira_period_changes.csv", index=False)

    t = c[c.tier == "A"].sort_values("rank")
    lines = [r"\begin{deluxetable*}{rllcccccccll}",
             r"\tablecaption{Mira variables whose period changes between the plate eras and whose Gaia DR4 period "
             r"lies beyond the late-era period in the direction of the change.\label{tab:mira}}",
             r"\tablehead{\colhead{\#} & \colhead{Name} & \colhead{Gaia DR4 source\_id} & \colhead{$G$} &"
             r" \colhead{$P_1$ (d)} & \colhead{$P_2$ (d)} & \colhead{$P_\mathrm{Gaia}$ (d)} &"
             r" \colhead{$P_\mathrm{ZTF}$ (d)} & \colhead{$\dot P/P$} & \colhead{$z_G$} & \colhead{Grade} & \colhead{Lit.}}",
             r"\startdata"]
    for r in t.itertuples():
        nm = r.name.replace("_", r"\_") if r.name else r"\nodata"
        pz = (f"{r.P_ztf:.0f}" + (r"$^a$" if r.ztf_alias else "")) if np.isfinite(r.P_ztf) else r"\nodata"
        rob = "" if r.robust else r"$^\dagger$"
        lit = r.lit_6dec if r.lit_6dec else r"\nodata"
        lines.append(f"{r.rank} & {nm} & {r.source_id} & {r.phot_g_mean_mag:.1f} & {pe(r.P_early, r.boot_early)} & "
                     f"{pe(r.P_late, r.boot_late)} & {pe(r.p_gaia, r.p_gaia_err)} & {pz} & "
                     f"${r.rate_dd * 1e3:+.2f}${rob} & ${r.z_gaia:+.1f}$ & {r.grade} & {lit} \\\\")
    lines[-1] = lines[-1].rstrip("\\ ")
    ylo, yhi = t.Y_early.agg(["min", "max"]), t.Y_late.agg(["min", "max"])
    zlo, zhi = t.Y_ztf.min(), t.Y_ztf.max()
    lines += [r"\enddata",
              (r"\tablecomments{$P_1$ and $P_2$ are the plate periods before 1953 and from 1968 on (mean epochs "
               f"{ylo['min']:.0f}--{ylo['max']:.0f} and {yhi['min']:.0f}--{yhi['max']:.0f}), with bootstrap errors. "
               r"$P_\mathrm{Gaia}$ is the Gaia DR4 period (photometry 2014.6--2020.1). $P_\mathrm{ZTF}$ is the ZTF period "
               f"(mean epochs {zlo:.0f}--{zhi:.0f}); \\nodata\\ means south of $-30^\\circ$ or too few unsaturated points. "
               r"$^a$On an alias of the Gaia period. "
               r"$\dot P/P$ is the rate between the plate eras in units of $10^{-3}$\,yr$^{-1}$ " f"(threshold {thr * 1e3:.2f}). "
               r"$z_G$ is the step from the late era to Gaia in units of its scatter over the stars that did not pass, "
               r"positive when it continues the change (Sec.~\ref{sec:mirameth}). "
               r"$^\dagger$The sign or at least half the rate is lost when one plate series is dropped. Grade: by eye "
               r"from the block periods and folds; known marks the two recovery stars, and alias a plate period on an "
               r"alias, so that the change is not real. Lit.: K, change already "
               r"published or shown in T.~Karlsson's maxima database; O, a published change with the opposite sign; N, "
               r"no change in \citet{templeton2005}, \citet{merchanbenitez2023}, that database or the SIMBAD "
               r"bibliography. " f"All {len(out)} stars that passed are in the machine-readable table.}}"),
              r"\end{deluxetable*}"]
    tex.write_text("\n".join(lines) + "\n")

    summary = {"n": len(out), "tiers": out.tier.value_counts().to_dict(),
               "n_simbad": int(c.oid.notna().sum()), "otypes": c.otype.value_counts().to_dict(),
               "n_var_otype": int(c.otype.isin(VAR_OTYPES | {"Mi*", "LP*", "C*", "S*", "sr*"}).sum()),
               "n_with_ztf": int(c.P_ztf.notna().sum()),
               "period_change_title_refs": {r["name"]: r["simbad_period_change_refs"] for _, r in out.iterrows()
                                            if isinstance(r["simbad_period_change_refs"], str)}}
    (od / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(tex)


if __name__ == "__main__":
    main()
