import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clean"))
sys.path.insert(0, str(HERE.parent / "search"))
from injection import load_control
from recovery_gate import load as load_session
from mira_rank_v2 import reliable

HOME = pathlib.Path.home() / "r1-gaia-data"
P = HOME / "paper"
D = HOME / "dasch"


def lc_rows(c, ref):
    det = c[c.use & c.det]
    ul = c[c.informative]
    a = pd.DataFrame({"year": det.year, "mag": det.mag, "kind": "det"})
    b = pd.DataFrame({"year": ul.year, "mag": ul.lim, "kind": "ul"})
    out = pd.concat([a, b]).sort_values("year")
    out["ref"] = ref
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mira-tag", default="v2_2026-12-06", help="Mira search folder mira_<tag>")
    ap.add_argument("--jitter-tag", default="v2_2026-12-06", help="Mira null folder mira_jitter_<tag>")
    ap.add_argument("--mira-csv", default="mira_table_v4_2026-12-15/mira_period_changes.csv",
                    help="Mira release table, relative to ~/r1-gaia-data/paper (names)")
    a = ap.parse_args()
    od = P / f"gallerydata_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    od.mkdir(parents=True)
    chk = {}

    rows = pd.read_parquet(D / "clean" / "zp_v1_2026-12-05" / "rows.parquet", columns=["sid", "year", "det", "use"])
    rows = rows[rows.use]
    rows["yr"] = np.floor(rows.year).astype(int)
    t = rows.groupby("yr").agg(n=("det", "size"), n_det=("det", "sum")).reset_index()
    t["n_ul"] = t.n - t.n_det
    t["n_stars"] = rows.sid.nunique()
    t.to_csv(od / "timeline_year.csv", index=False)
    chk["timeline_first_year"], chk["timeline_last_year"] = int(t.yr.min()), int(t.yr.max())

    c, ref, _, _ = load_session("tyc_2505-672-1", False)
    tl = lc_rows(c, ref)
    tl.to_csv(od / "tyc_lc.csv", index=False)
    w = tl[(tl.year > 1942.5) & (tl.year < 1945.5)]
    chk["tyc_ref"] = ref
    chk["tyc_in_1942.5_1945.5"] = {"n": len(w), "faint_or_ul": int(((w.kind == "ul") | (w.mag > ref + 0.5)).sum())}

    mi = pd.read_csv(P / a.mira_csv)
    vid = "gdr4_" + str(mi.loc[mi.name == "V391 Cyg", "gaia_dr4_source_id"].iloc[0])
    c, ref = load_control(vid)
    lc_rows(c, ref).to_csv(od / "v391_lc.csv", index=False)
    e = c[c.use & c.det & (c.year >= 1925) & (c.year < 1953)]
    freq = 1 / np.linspace(300, 700, 4001)
    pw = LombScargle(e.jd.values, e.mag.values).power(freq)
    pd.DataFrame({"period_d": 1 / freq, "power": pw}).to_csv(od / "v391_ls.csv", index=False)
    chk["v391"] = {"id": vid, "n_det_1925_1953": len(e), "ls_peak_d": float(1 / freq[np.argmax(pw)]),
                   "power_at_405": float(pw[np.argmin(np.abs(1 / freq - 405))]), "power_max": float(pw.max())}

    sc = pd.read_csv(D / "search" / "a2_v1_2026-12-06" / "screen.csv")
    s_aps = sc[(np.abs(sc.ra - 227.352) < 0.05) & (np.abs(sc.dec + 72.063) < 0.05)]
    chk["s_aps_match"] = len(s_aps)
    if len(s_aps):
        c, ref = load_control(s_aps.id.iloc[0])
        lc_rows(c, ref).to_csv(od / "saps_lc.csv", index=False)

    inj = pd.read_parquet(D / "clean" / "ebinj_v1_2026-12-06" / "inj_scored.parquet",
                          columns=["depth", "n_det_in_true", "rec_either"])
    inj.to_csv(od / "eb_inj.csv", index=False)

    rep = json.loads((D / "clean" / "inject_v1_2026-12-05" / "report.json").read_text())
    thr = rep["bls"]["null_snr_99"]
    bi = pd.read_parquet(D / "clean" / "inject_v1_2026-12-05" / "bls_inj.parquet")
    bi["rec"] = (np.abs(bi.period / bi.P_inj - 1) < 0.01) & (bi.snr >= thr)
    bi[["depth", "P_inj", "rec"]].to_csv(od / "bls_inj.csv", index=False)
    chk["bls_1mag_400_1000"] = float(bi[(bi.depth == 1.0) & (bi.P_inj > 400) & (bi.P_inj <= 1000)].rec.mean())

    si = pd.read_parquet(D / "clean" / "se2_v3x_2026-12-05" / "inj.parquet")
    sn = pd.read_parquet(D / "clean" / "se2_v3x_2026-12-05" / "null.parquet")
    srep = json.loads((D / "clean" / "se2_v3x_2026-12-05" / "report.json").read_text())
    model = min(srep, key=lambda m: abs(srep[m].get("two_series", {}).get("thr_far_1pct", 99) - 14.109)
                if isinstance(srep[m], dict) else 99)
    z2 = sn.loc[sn.model == model, "z"].where(sn.loc[sn.model == model, "n_series"] >= 2, -np.inf)
    thr2 = float(np.quantile(z2, 0.99))
    s = si[si.model == model].copy()
    s["rec"] = (np.abs(s.cen - s.cen_inj) <= (s.dur_inj + s.dur) / 2) & (s.z >= thr2) & (s.n_series >= 2)
    s[["depth", "n_inside", "rec"]].to_csv(od / "se_inj.csv", index=False)
    g = s[s.depth >= 1.0].groupby(pd.cut(s[s.depth >= 1.0].n_inside, [9, 19, 39, 79, 10 ** 6])).rec.mean()
    chk["se_model"], chk["se_thr2"] = model, thr2
    chk["se_rec_1mag_by_plates"] = [round(float(v), 3) for v in g.values]

    st = pd.read_parquet(D / "search" / f"mira_{a.mira_tag}" / "stars.parquet")
    jr = pd.read_parquet(D / "clean" / f"mira_jitter_{a.jitter_tag}" / "runs.parquet")
    st["mira_like"] = st.amp_g_main >= 0.75
    for df in (st, jr):
        for era in ("early", "late"):
            df[f"rel_{era}"] = reliable(df, era)
        df["both"] = df.rel_early & df.rel_late
        df["rate_dd"] = np.log(df.P_late / df.P_early) / (df.Y_late - df.Y_early)
    base = st[(st.error == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2) & (st.gaia_rel_err < 0.02)]
    pop = base[base.both][["id", "rate_dd", "P_early", "P_late", "Y_early", "Y_late", "p_gaia"]].copy()
    cand = pd.read_csv(D / "search" / f"mira_{a.mira_tag}" / "candidates_v3.csv")[["id", "tier", "rank"]]
    pop = pop.merge(cand, on="id", how="left")
    pop.to_csv(od / "mira_pop.csv", index=False)
    null = jr[(jr.sigma == 0.02) & (jr.rate_inj == 0) & jr.both][["rate_dd"]]
    null.to_csv(od / "mira_null.csv", index=False)
    chk["mira_pop_n"] = len(pop)
    chk["mira_null_n"] = len(null)
    chk["mira_null_abs99"] = float(null.rate_dd.abs().quantile(0.99))
    chk["mira_pass_n"] = int(pop.tier.isin(["A", "B", "C"]).sum())
    rk = json.loads((D / "search" / f"mira_{a.mira_tag}" / "rank_v3.json").read_text())
    chk["mira_rank"] = {k: rk[k] for k in ("threshold_abs_rate_dd", "pop_median_dd") if k in rk}
    chk["mira_tiers"] = pop.tier.value_counts().to_dict()

    eb = pd.read_parquet(D / "search" / "eb_v1_2026-12-06" / "stars.parquet",
                         columns=["id", "error", "depth_gaia", "pass_b", "pass_m"])
    eb["pass"] = eb.pass_b.fillna(False) | eb.pass_m.fillna(False)
    eb[["id", "depth_gaia", "pass"]].to_csv(od / "eb_depth.csv", index=False)
    chk["eb_searched"], chk["eb_pass"] = len(eb), int(eb["pass"].sum())

    et = D / "search" / "ebtiming_v5_2026-12-08"
    er = pd.read_parquet(et / "eras.parquet")
    er.to_csv(od / "eb_eras.csv", index=False)
    es = pd.read_parquet(et / "stars.parquet", columns=["id", "P", "n_eras", "n_plate_eras", "eras_used", "dchi2",
                                                        "robust"])
    es.to_csv(od / "eb_timing_stars.csv", index=False)
    chk["eb_timing_ge3_eras_2plate"] = int(((es.n_eras >= 3) & (es.n_plate_eras >= 2)).sum())

    (od / "checks.json").write_text(json.dumps(chk, indent=2, default=str))
    print(json.dumps(chk, indent=2, default=str))
    for f in sorted(od.iterdir()):
        print(f.name)


if __name__ == "__main__":
    main()
