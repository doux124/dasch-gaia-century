import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
S = HOME / "dasch" / "search"
STARS = {"gdr4_5366413103505294976": ("ASAS J103333-4637.1", 1), "gdr4_5865723839347314816": ("SY Cen", 2)}
JD0 = 2455197.5


def wfit(x, y, e, deg):
    w = 1 / e
    A = np.vander(x, deg + 1)
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    chi2 = float((((A @ coef) - y) * w) ** 2 @ np.ones(len(y)))
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    dof = len(y) - deg - 1
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    return coef, np.sqrt(np.diag(cov) * scale), chi2, dof


def jd_to_date(jd):
    return pd.Timestamp("1858-11-17") + pd.to_timedelta(jd - 2400000.5, unit="D")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = S / f"ebnote_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    er = pd.read_parquet(S / "ebtiming_v5_2026-12-08" / "eras.parquet")
    mi = pd.read_csv(S / "ebminima_v3_2026-12-08" / "minima.csv")
    su = pd.read_csv(S / "ebminima_v3_2026-12-08" / "summary.csv")
    rows, fits = [], {}
    for sid, (name, fold) in STARS.items():
        e = er[(er.id == sid) & np.isfinite(er.s)]
        P = float(e.P.iloc[0])
        dur_d = float(e.dur.iloc[0]) * P
        for r in e.itertuples():
            rows.append(dict(id=sid, name=name, src="Gaia DR4" if r.era == "G" else f"DASCH {r.era}", year=r.year,
                             oc=r.s * P, err=r.s_err * P, n=r.n_in))
        s_p = su[(su.id == sid) & (su.ecl == "p")].iloc[0]
        rows.append(dict(id=sid, name=name, src="ASAS-3", year=s_p.asas_year, oc=s_p.asas_oc_d, err=s_p.asas_err_d,
                         n=np.nan))
        t = mi[(mi.id == sid) & (mi.src == "tess") & mi.ecl.isin(["p", "p2"])].copy()
        rms = su[(su.id == sid)].set_index("ecl").tess_rms_d
        for r in t.itertuples():
            rows.append(dict(id=sid, name=name, src="TESS", year=r.year, oc=r.oc_d, err=float(rms[r.ecl]), n=np.nan,
                             t_bjd=r.t_min + JD0, cycle_true=r.cycle * fold + (1 if r.ecl == "p2" else 0)))
        d = pd.DataFrame([x for x in rows if x["id"] == sid])
        x, y, ee = d.year.values - 2000.0, d.oc.values, d.err.values
        (l1, l0), le, chi_l, dof_l = wfit(x, y, ee, 1)
        (c2, c1, c0), ce, chi_q, dof_q = wfit(x, y, ee, 2)
        Pt = P / fold
        f = dict(name=name, P_century_true=Pt, eclipse_width_d=dur_d, n_points=len(d),
                 n_by_src=d.src.value_counts().to_dict(),
                 linear=dict(chi2=chi_l, dof=dof_l), quadratic=dict(chi2=chi_q, dof=dof_q, c_d_per_yr2=c2,
                                                                     c_err=float(ce[0])),
                 dchi2=chi_l - chi_q,
                 dPdt_d_per_yr=2 * c2 * Pt / 365.25, dPdt_err=2 * float(ce[0]) * Pt / 365.25)
        f["dPdt_s_per_yr"] = f["dPdt_d_per_yr"] * 86400
        f["dPdt_s_per_yr_err"] = f["dPdt_err"] * 86400
        f["P_over_Pdot_yr"] = Pt / abs(f["dPdt_d_per_yr"])
        nt = d.src != "TESS"
        (c2n, _, _), cen, chi_qn, dof_qn = wfit(x[nt], y[nt], ee[nt], 2)
        (_, _), _, chi_ln, _ = wfit(x[nt], y[nt], ee[nt], 1)
        f["no_tess"] = dict(dchi2=chi_ln - chi_qn, dPdt_s_per_yr=2 * c2n * Pt / 365.25 * 86400,
                            dPdt_err=2 * float(cen[0]) * Pt / 365.25 * 86400)
        pl = d[d.src.str.startswith("DASCH")]
        (sl, _), sle, _, _ = wfit(pl.year.values - 2000.0, pl.oc.values, pl.err.values, 1)
        f["P_plates_A_to_C"] = Pt * (1 + sl / 365.25)
        f["P_plates_err"] = Pt * float(sle[0]) / 365.25
        f["plates_mid_year"] = float(np.average(pl.year, weights=pl.err ** -2.0))
        a3, g = d[d.src == "ASAS-3"].iloc[0], d[d.src == "Gaia DR4"].iloc[0]
        sl_ag = (g.oc - a3.oc) / (g.year - a3.year)
        f["P_asas_gaia"] = Pt * (1 + sl_ag / 365.25)
        f["P_asas_gaia_err"] = Pt * np.hypot(g.err, a3.err) / (g.year - a3.year) / 365.25
        f["asas_gaia_mid_year"] = float((g.year + a3.year) / 2)
        tt = d[d.src == "TESS"]
        Em = np.round(np.average(tt.cycle_true, weights=tt.err ** -2.0))
        (B, A0), Be, chi_t, dof_t = wfit(tt.cycle_true.values.astype(float) - Em, tt.t_bjd.values, tt.err.values, 1)
        f["P_tess"], f["P_tess_err"] = B, float(Be[0])
        f["tess_T0_bjd"], f["tess_T0_err"], f["tess_chi2"], f["tess_dof"] = A0, float(Be[1]), chi_t, dof_t
        f["tess_years"] = [float(tt.year.min()), float(tt.year.max())]
        f["tess_mid_year"] = float(np.average(tt.year, weights=tt.err ** -2.0))
        f["mean_dPdt_plates_to_tess_s_per_yr"] = (B - f["P_plates_A_to_C"]) / (f["tess_mid_year"] -
                                                                              f["plates_mid_year"]) * 86400
        f["mean_dPdt_err"] = np.hypot(f["P_plates_err"], f["P_tess_err"]) / (f["tess_mid_year"] -
                                                                             f["plates_mid_year"]) * 86400
        (ts, ti), _, _, _ = wfit(tt.year.values - 2000.0, tt.oc.values, tt.err.values, 1)
        ea = d[d.src == "DASCH A"]
        if len(ea):
            pred = ti + ts * (ea.year.values[0] - 2000.0)
            f["eraA_year"] = float(ea.year.values[0])
            f["eraA_oc_obs"], f["eraA_oc_err"] = float(ea.oc.values[0]), float(ea.err.values[0])
            f["eraA_oc_if_tess_P"] = float(pred)
            f["eraA_offset_widths"] = float((pred - ea.oc.values[0]) / dur_d)
        jd27, jd28 = 2461406.5, 2461771.5
        E = np.arange(np.ceil((jd27 - A0) / B), np.floor((jd28 - A0) / B) + 1)
        tp = A0 + B * E
        sig = np.sqrt(f["tess_T0_err"] ** 2 + (E * f["P_tess_err"]) ** 2)
        f["pred_2027"] = [dict(E=int(k), bjd=round(float(v), 4), err_d=round(float(s), 4),
                               utc=str(jd_to_date(v).round("min"))) for k, v, s in zip(E, tp, sig)]
        fits[sid] = f
    od.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(od / "points.csv", index=False)
    (od / "fits.json").write_text(json.dumps(fits, indent=1, default=float))
    for sid, f in fits.items():
        print(f"\n{f['name']}: P_century {f['P_century_true']:.6f}  width {f['eclipse_width_d']:.3f} d  n {f['n_by_src']}")
        print(f"  lin chi2 {f['linear']['chi2']:.1f}/{f['linear']['dof']}  quad chi2 {f['quadratic']['chi2']:.1f}/"
              f"{f['quadratic']['dof']}  dchi2 {f['dchi2']:.1f}")
        print(f"  dP/dt {f['dPdt_s_per_yr']:.3f} +- {f['dPdt_s_per_yr_err']:.3f} s/yr  P/Pdot {f['P_over_Pdot_yr']:.3g} yr"
              f"  (no TESS: dchi2 {f['no_tess']['dchi2']:.1f}, {f['no_tess']['dPdt_s_per_yr']:.3f} +- "
              f"{f['no_tess']['dPdt_err']:.3f} s/yr)")
        print(f"  P plates A-C {f['P_plates_A_to_C']:.6f} +- {f['P_plates_err']:.6f} (mid {f['plates_mid_year']:.0f})"
              f"   P ASAS-3 to Gaia {f['P_asas_gaia']:.6f} +- {f['P_asas_gaia_err']:.6f} (mid "
              f"{f['asas_gaia_mid_year']:.0f})   P TESS {f['P_tess']:.6f} +- {f['P_tess_err']:.6f} "
              f"({f['tess_years'][0]:.1f}-{f['tess_years'][1]:.1f}, mid {f['tess_mid_year']:.1f}, chi2 "
              f"{f['tess_chi2']:.1f}/{f['tess_dof']})")
        print(f"  mean dP/dt plates to TESS {f['mean_dPdt_plates_to_tess_s_per_yr']:.3f} +- {f['mean_dPdt_err']:.3f} s/yr;"
              f"  TESS ephemeris Min I = {f['tess_T0_bjd']:.4f} (+- {f['tess_T0_err']:.4f}) + {f['P_tess']:.6f} E")
        if "eraA_year" in f:
            print(f"  era A {f['eraA_year']:.1f}: O-C {f['eraA_oc_obs']:+.3f} +- {f['eraA_oc_err']:.3f}; with TESS P "
                  f"{f['eraA_oc_if_tess_P']:+.3f} ({f['eraA_offset_widths']:+.1f} widths)")
        print("  2027 primaries:", ", ".join(f"{p['utc'][:16]} ({p['bjd']})" for p in f["pred_2027"][:4]), "...")


if __name__ == "__main__":
    main()
