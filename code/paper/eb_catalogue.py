import argparse
import io
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import requests
from astropy.table import Table

HOME = pathlib.Path.home() / "r1-gaia-data"
S = HOME / "dasch" / "search"
G = HOME / "gaia_dr4"
OUT = HOME / "paper"
JD0 = 2455197.5
SIMBAD_TAP = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
R_MATCH = 5.0
BATCH = 20
VAR_PREFIX = ("V* ", "NSV ", "ASAS ", "ASASSN-V ", "NSVS ", "ZTF J", "ATO J", "EPIC ", "OGLE ", "Kepler ", "KIC ",
              "MASTER ", "CSS_", "SV* ", "GDS J", "TYC ")
VAR_ID = ("V* ", "NSV ", "ASAS ", "ASASSN-V ", "NSVS ", "ZTF J", "ATO J", "OGLE ", "SV* ", "GDS J", "CSS_",
          "CRTS J")
VAR_OTYPES = {"EB*", "Al*", "bL*", "WU*", "EB?", "V*", "V*?", "Ir*", "Pu*", "RR*", "Ce*", "LP*", "Mi*", "SB*", "El*",
              "RS*", "BY*", "Ro*", "Er*", "Ae*", "Or*", "TT*", "WR*", "Be*", "s*b", "C*", "S*"}


def line_fit(E, s, e):
    w = 1.0 / e ** 2
    Ebar = float((w * E).sum() / w.sum())
    x = E - Ebar
    A = np.vstack([np.ones_like(x), x]).T
    W = np.diag(w)
    cov = np.linalg.inv(A.T @ W @ A)
    a, b = cov @ A.T @ W @ s
    chi2 = float((((A @ np.array([a, b])) - s) ** 2 * w).sum())
    dof = len(E) - 2
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    return float(a), float(b), float(np.sqrt(cov[0, 0] * scale)), float(np.sqrt(cov[1, 1] * scale)), Ebar, chi2, dof


def tap(query, upload=None):
    files = {"t": ("t.vot", upload, "application/x-votable+xml")} if upload is not None else None
    data = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query}
    if upload is not None:
        data["UPLOAD"] = "t,param:t"
    r = requests.post(SIMBAD_TAP, data=data, files=files, timeout=300)
    r.raise_for_status()
    if b'value="ERROR"' in r.content[:4000]:
        raise RuntimeError(r.text[:2000])
    return Table.read(io.BytesIO(r.content), format="votable").to_pandas()


def vot(df):
    b = io.BytesIO()
    Table.from_pandas(df).write(b, format="votable")
    return b.getvalue()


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
        m[c] = m[c].astype(str).str.strip()
    n5 = m.groupby("id").size().rename("n_simbad_5as")
    best = m.sort_values("sep").drop_duplicates("id").set_index("id")
    oids = pd.DataFrame({"oid": best.oid.astype(np.int64).unique()})
    chunks = [oids.iloc[i:i + BATCH] for i in range(0, len(oids), BATCH)]
    ids = pd.concat([tap("SELECT u.oid, i.id FROM TAP_UPLOAD.t AS u JOIN ident AS i ON i.oidref = u.oid", vot(o))
                     for o in chunks], ignore_index=True)
    var = pd.concat([tap("""SELECT u.oid, v.vartyp, v.period, v.vmax, v.vmin, v.bibcode FROM TAP_UPLOAD.t AS u
                 JOIN mesVar AS v ON v.oidref = u.oid""", vot(o)) for o in chunks], ignore_index=True)
    ids["id"] = ids["id"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    best["main_id"] = best["main_id"].str.replace(r"\s+", " ", regex=True).str.strip()
    for c in ("vartyp", "bibcode"):
        var[c] = var[c].astype(str)
    return best, n5, ids, var


def names_for(oid, ids):
    lst = ids.loc[ids.oid == oid, "id"].tolist()
    pick = lambda pre: next((x for x in lst if x.startswith(pre)), "")
    return {"name_vstar": pick("V* "), "name_asas": pick("ASAS "), "name_asassn": pick("ASASSN-V "),
            "name_nsvs": pick("NSVS "), "name_tyc": pick("TYC "), "name_hd": pick("HD "), "name_tic": pick("TIC "),
            "var_id": any(x.startswith(VAR_ID) for x in lst)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-simbad", action="store_true")
    a = ap.parse_args()
    od = OUT / f"eb_catalogue_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")

    st = pd.read_parquet(S / "ebtiming_v5_2026-12-08" / "stars.parquet")
    er = pd.read_parquet(S / "ebtiming_v5_2026-12-08" / "eras.parquet")
    se = pd.read_csv(S / "eb_v1_2026-12-06" / "candidates.csv")
    a1 = pd.read_parquet(G / "tier_a1_2026-12-02.parquet")
    a1.columns = a1.columns.str.lower()
    fe = pd.read_parquet(G / "tier_a1_freq_err_2026-12-11.parquet")
    a1["id"] = "gdr4_" + a1.source_id.astype(str)
    fe["id"] = "gdr4_" + fe.source_id.astype(str)

    rows = []
    for r in st.itertuples():
        e = er[(er.id == r.id) & np.isfinite(er.s) & np.isfinite(er.s_err)].sort_values("year")
        rec = {"id": r.id, "P_search": r.P, "kind": r.kind, "n_eras": len(e), "eras_used": "".join(e.era),
               "year_first": e.year.min() if len(e) else np.nan, "year_last": e.year.max() if len(e) else np.nan}
        if len(e) >= 2:
            A, B, sa, sb, Ebar, chi2, dof = line_fit(e.E.values, e.s.values, e.s_err.values)
            k = int(np.rint(Ebar))
            P = r.P
            tmin = r.T0 + (k + r.phi_e + A + B * (k - Ebar)) * P
            rec.update(P_cent=P * (1 + B), P_cent_err=P * sb, Tmin_bjd=JD0 + tmin,
                       Tmin_err=P * np.hypot(sa, sb * (k - Ebar)), Tmin_cycle_ref=Ebar, chi2_line=chi2, dof_line=dof,
                       oc_range_d=float((e.s.max() - e.s.min()) * P))
        else:
            rec.update(P_cent=np.nan, P_cent_err=np.nan, Tmin_bjd=np.nan, Tmin_err=np.nan, Tmin_cycle_ref=np.nan,
                       chi2_line=np.nan, dof_line=np.nan, oc_range_d=np.nan)
        rows.append(rec)
    cat = pd.DataFrame(rows)
    cat = cat.merge(st[["id", "dchi2", "robust", "pass", "pdot", "dur", "T0", "phi_e", "P0", "depth_gaia",
                        "model_type", "score"]], on="id", how="left")
    cat = cat.merge(se[["id", "rank", "n_use", "z_b", "z_m", "pass_b", "pass_m", "n_b", "n_m", "ns_b", "ns_m", "ref",
                        "mad_s"]], on="id", how="left")
    cat = cat.merge(a1[["id", "source_id", "ra", "dec", "pmra", "pmdec", "parallax", "g_median", "phot_bp_mean_mag",
                        "phot_rp_mean_mag", "ruwe", "derived_secondary_ecl_depth", "derived_secondary_ecl_phase"]],
                    on="id", how="left")
    cat = cat.merge(fe[["id", "frequency", "frequency_error"]], on="id", how="left")
    cat["P_gaia"] = 1.0 / cat.frequency
    cat["P_gaia_err"] = cat.frequency_error / cat.frequency ** 2
    cat["dP"] = cat.P_cent - cat.P_gaia
    cat["z_P"] = cat.dP / np.hypot(cat.P_cent_err, cat.P_gaia_err)
    cat["rel_err_cent"] = cat.P_cent_err / cat.P_cent
    cat["rel_err_gaia"] = cat.P_gaia_err / cat.P_gaia
    cat["ns_pass"] = np.where(cat.pass_m & (~cat.pass_b | (cat.z_m >= cat.z_b)), cat.ns_m, cat.ns_b)

    summary = {"n": len(cat), "n_cent": int(cat.P_cent.notna().sum()),
               "eras_used": cat.eras_used.value_counts().to_dict(),
               "median_baseline_yr": float((cat.year_last - cat.year_first).median()),
               "median_rel_err_cent": float(cat.rel_err_cent.median()),
               "median_rel_err_gaia": float(cat.rel_err_gaia.median()),
               "n_gain_gt10": int((cat.rel_err_gaia / cat.rel_err_cent > 10).sum()),
               "abs_zP_gt3": int((cat.z_P.abs() > 3).sum())}

    od.mkdir(parents=True)
    if not a.no_simbad:
        best, n5, ids, var = simbad(cat)
        cat = cat.merge(best[["oid", "main_id", "otype", "sep"]].rename(columns={"sep": "simbad_sep"}),
                        left_on="id", right_index=True, how="left")
        cat = cat.merge(n5, left_on="id", right_index=True, how="left")
        nm = pd.DataFrame([{"id": r.id, **names_for(r.oid, ids)} for r in cat.itertuples() if pd.notna(r.oid)])
        cat = cat.merge(nm, on="id", how="left")
        cat["var_known_simbad"] = cat.var_id.fillna(False).astype(bool) | cat.otype.isin(VAR_OTYPES)
        vp = var[var.period > 0].groupby("oid").agg(simbad_periods=("period", lambda v: ";".join(f"{x:.6g}" for x in v)),
                                                    simbad_period_refs=("bibcode", ";".join))
        cat = cat.merge(vp, left_on="oid", right_index=True, how="left")
        ids.to_csv(od / "simbad_ids.csv", index=False)
        var.to_csv(od / "simbad_var.csv", index=False)
        summary.update(n_simbad=int(cat.oid.notna().sum()), n_var_known_simbad=int(cat.var_known_simbad.sum()),
                       n_vstar=int((cat.name_vstar.fillna("") != "").sum()),
                       otypes=cat.otype.value_counts().head(15).to_dict())
    cat = cat.sort_values("rank")
    cat.to_parquet(od / "catalogue.parquet", index=False)
    cat.to_csv(od / "catalogue.csv", index=False)
    (od / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
