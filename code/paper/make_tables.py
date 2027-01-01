import argparse
import math
import pathlib
import sys

import numpy as np
import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data" / "paper"
MS = pathlib.Path(__file__).resolve().parents[2] / "manuscript" / "paper_2026-12"


def pe(v, e):
    if not (np.isfinite(v) and np.isfinite(e)) or e <= 0:
        return f"{v:.4f}" if np.isfinite(v) else "\\nodata"
    nd = max(0, 1 - int(math.floor(math.log10(e))))
    digits = int(round(e * 10 ** nd))
    if digits >= 100:
        nd -= 1
        digits = int(round(e * 10 ** nd))
    return f"{v:.{nd}f}({digits})"


def short_name(r):
    m = r.main_id if isinstance(r.main_id, str) else ""
    if m.startswith("V* "):
        return m[3:]
    if m.startswith(("Gaia DR", "UCAC4", "2MASS", "GSC", "TIC")) or m in ("", "nan"):
        for c in ("name_asas", "name_asassn", "name_nsvs", "name_tyc", "name_hd"):
            v = getattr(r, c, "")
            if isinstance(v, str) and v:
                return v
        return ""
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eb", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--check", help="eb_period_check tag whose flags go into the release CSV")
    ap.add_argument("--no-tex", action="store_true", help="write only the release CSV")
    ap.add_argument("--err-scale", type=float, default=1.0, help="factor on the century period and T_min errors")
    a = ap.parse_args()
    tex = MS / "tab_eb.tex"
    rel = HOME / f"release_{a.tag}" / "eb_century_ephemerides.csv"
    if (tex.exists() and not a.no_tex) or rel.exists():
        sys.exit("outputs exist; they are never overwritten")
    c = pd.read_parquet(HOME / f"eb_catalogue_{a.eb}" / "catalogue.parquet")
    c["name"] = [short_name(r) for r in c.itertuples()]
    if a.check:
        fl = pd.read_csv(HOME / f"eb_period_check_{a.check}" / "flags.csv")
        c = c.merge(fl, on="id", how="left", validate="one_to_one")
    else:
        c["equal_eclipses"], c["P_lit"], c["lit_bibcode"], c["verdict"] = False, np.nan, "", ""
    c = c.sort_values("ra").reset_index(drop=True)
    c["P_cent_err_formal"] = c.P_cent_err
    c["P_cent_err"] = c.P_cent_err * a.err_scale
    c["Tmin_err"] = c.Tmin_err * a.err_scale

    out = pd.DataFrame({
        "gaia_dr4_source_id": c.source_id, "name": c.name, "ra_deg": c.ra.round(6), "dec_deg": c.dec.round(6),
        "g_mag": c.g_median.round(3), "gaia_depth_mag": c.depth_gaia.round(3), "eclipse_width_phase": c.dur.round(4),
        "p_gaia_d": c.P_gaia, "p_gaia_err_d": c.P_gaia_err, "p_century_d": c.P_cent, "p_century_err_d": c.P_cent_err,
        "p_century_err_formal_d": c.P_cent_err_formal, "tmin_hjd_bjd": c.Tmin_bjd, "tmin_err_d": c.Tmin_err, "eras": c.eras_used, "year_first": c.year_first.round(1),
        "year_last": c.year_last.round(1), "z_p": c.z_P.round(2), "dchi2_bend": c.dchi2.round(2),
        "plate_score": np.where(c.pass_m & (~c.pass_b | (c.z_m >= c.z_b)), "m", "b"),
        "simbad_main_id": c.main_id, "simbad_otype": c.otype,
        "known_variable_outside_gaia": c.var_id.fillna(False).astype(bool),
        "p_published_d": c.P_lit, "p_published_ref": c.lit_bibcode,
        "period_verdict": c.verdict.fillna("").where(c.verdict.fillna("") != "",
                                                     np.where(c.P_lit.notna(), "agree", "")),
        "equal_eclipses_gaia_model": c.equal_eclipses.fillna(False).astype(bool)})
    rel.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(rel, index=False)
    if a.no_tex:
        print(f"{rel} ({len(out)} rows)")
        return

    sel = c[c.P_cent.notna()].head(a.n)
    lines = [r"\begin{deluxetable*}{lllcclcc}",
             r"\tablecaption{Century ephemerides of Gaia DR4 eclipsing binaries timed on the plates (excerpt).\label{tab:eb}}",
             r"\tablehead{\colhead{Gaia DR4 source\_id} & \colhead{Name} & \colhead{$G$} & \colhead{$P_\mathrm{Gaia}$ (d)} &"
             r" \colhead{$P_\mathrm{cent}$ (d)} & \colhead{$T_\mathrm{min}$ (HJD/BJD$-$2400000)} & \colhead{Eras} &"
             r" \colhead{Span (yr)}}",
             r"\startdata"]
    for r in sel.itertuples():
        nm = r.name.replace("_", r"\_") if r.name else r"\nodata"
        span = f"{r.year_first:.0f}--{r.year_last:.0f}"
        lines.append(f"{r.source_id} & {nm} & {r.g_median:.2f} & {pe(r.P_gaia, r.P_gaia_err)} & "
                     f"{pe(r.P_cent, r.P_cent_err)} & {pe(r.Tmin_bjd - 2400000, r.Tmin_err)} & {r.eras_used} & {span} \\\\")
    lines[-1] = lines[-1].rstrip("\\ ")
    lines += [r"\enddata",
              r"\tablecomments{Eras: A, plates before 1925; B, 1925--1953; C, 1968--1990; G, Gaia DR4 epoch photometry. "
              r"$P_\mathrm{cent}$ and $T_\mathrm{min}$ were obtained from a straight line through the era O$-$C values, and their "
              rf"errors are the formal errors multiplied by {a.err_scale:.2f} (Sec.~\ref{{sec:ebmeth}}). $T_\mathrm{{min}}$ combines plate "
              r"times in HJD with Gaia times in BJD, which differ by at most about 2\,min. Stars with "
              r"equal eclipses in the Gaia model may have twice their true period (Sec.~\ref{sec:ebres}). The full table "
              rf"of {len(out)} stars is available in machine-readable form.}}",
              r"\end{deluxetable*}"]
    tex.write_text("\n".join(lines) + "\n")
    print(f"{tex}\n{rel} ({len(out)} rows)")


if __name__ == "__main__":
    main()
