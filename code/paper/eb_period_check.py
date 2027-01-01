import argparse
import io
import json
import pathlib
import sys
import zipfile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = pathlib.Path.home() / "r1-gaia-data"
OUT = HOME / "paper"
EPOCH = HOME / "gaia_dr4" / "epoch_phot" / "epoch_priority_2026-12-07_b5"
MS = pathlib.Path(__file__).resolve().parents[2] / "manuscript" / "paper_2026-12"
GAIA_CATS = ("2022yCat.1357", "2022yCat.1358", "2018yCat.1345", "2019A&A...625A..14R")
EQUAL_DEPTH = 0.8
VERDICT = {
    "V* BH Gem": ("G2", "equal eclipses at 0 and 0.5"),
    "ASAS J175110-2921.3": ("G2", "equal eclipses at 0 and 0.5"),
    "V* V536 Cyg": ("G2", "equal eclipses at 0 and 0.5; TESS agrees"),
    "ASAS J102734-1944.2": ("U", "2:1, published period 0.9% off; minima look equal but the primary bottom is barely "
                            "sampled and Gaia's model gives d2/d1 0.53"),
    "HD 36412": ("G3", "a Gaia point in eclipse at phase 1/3"),
    "V* V643 Ori": ("G1/2", "unequal eclipses 0.5 apart at the published period"),
    "UCAC4 198-066474": ("L/2", "unequal minima at 0 and 0.5"),
    "ASAS J224639+2058.3": ("U", "2:1; minima look unequal but the secondary bottom is sampled by two points"),
    "[WWV2004] J1800336+330800": ("L/2", "unequal minima; published period 2% off half of ours"),
    "V* V769 Ori": ("L", "published period 0.8% off"),
    "LS II +37 97": ("L", "published period 0.4% off"),
    "HAT 622-15132": ("L", "published period 0.3% off"),
    "UNSW-V 212": ("L", "eccentric, secondary at 0.54; published period near a third"),
    "NSVS 8668069": ("L", "published period unrelated"),
    "ASAS J150327-1135.4": ("L", "published period unrelated"),
    "TYC 8934-2114-1": ("U", "3:2; Gaia samples only the primary"),
    "V* HU Per": ("U", "near 3:2"),
    "ASAS J151849-4942.3": ("U", "near 3:2; eccentric"),
    "AG+49 1145": ("U", "2:1; minima nearly equal"),
    "OGLE J050827.55-693725.1": ("U", "2:1; few cycles in Gaia"),
    "OGLE BRIGHT-LMC-LPV-30": ("U", "2:1, published period 1.1% off; smooth, equal minima at 0 and 0.5"),
    "V* BI Del": ("GX", "Gaia fold at 7.2523 d shows the published eclipses; 95.29 d rests on one deep event"),
}
RATIOS = {"1": 1.0, "2": 2.0, "1/2": 0.5, "3": 3.0, "1/3": 1 / 3, "3/2": 1.5, "2/3": 2 / 3}
TOL = 2e-3
JD_GAIA = 2455197.5


def gaia_index():
    idx = {}
    for z in sorted(EPOCH.glob("batch_*.zip")):
        for nm in zipfile.ZipFile(z).namelist():
            idx[int(nm.rsplit("_", 1)[1].removesuffix(".csv"))] = (z, nm)
    return idx


def load_gaia(idx, sid):
    if sid not in idx:
        return None
    z, nm = idx[sid]
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read(nm)), usecols=["g_obs_time", "g_mag"])
    return d[np.isfinite(d.g_obs_time) & np.isfinite(d.g_mag)]


def nearest(R):
    k, v = min(RATIOS.items(), key=lambda kv: abs(np.log(R / kv[1])))
    return k, abs(R / v - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eb", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = OUT / f"eb_period_check_{a.tag}"
    tex = MS / "tab_eb_alias.tex"
    if od.exists() or tex.exists():
        sys.exit("outputs exist; they are never overwritten")
    src = OUT / f"eb_catalogue_{a.eb}"
    c = pd.read_parquet(src / "catalogue.parquet")
    v = pd.read_csv(src / "simbad_var.csv")
    v = v[(v.period > 0) & ~v.bibcode.astype(str).str.startswith(GAIA_CATS)]

    rows = []
    for r in c[c.oid.notna()].itertuples():
        vv = v[v.oid == r.oid]
        if not len(vv):
            continue
        P = r.P_cent if np.isfinite(r.P_cent) else r.P_search
        cand = []
        for x in vv.itertuples():
            k, dev = nearest(P / x.period)
            cand.append((k != "1", dev, k, x.period, x.bibcode))
        cand.sort()
        _, dev, k, Plit, bib = cand[0]
        cls = ("agree" if k == "1" else "doubled" if k == "2" else "halved" if k == "1/2" else "alias") \
            if dev < TOL else "other"
        dsec = (r.derived_secondary_ecl_phase - r.phi_e) % 1 if np.isfinite(r.derived_secondary_ecl_phase) else np.nan
        rows.append({"id": r.id, "source_id": r.source_id, "main_id": r.main_id, "P": P, "has_cent": np.isfinite(r.P_cent),
                     "P_gaia": r.P_gaia, "P_lit": Plit, "lit_bibcode": bib, "ratio": P / Plit, "nearest": k,
                     "dev": dev, "class": cls, "n_lit": len(vv), "eras": r.eras_used, "depth": r.depth_gaia,
                     "sec_depth": r.derived_secondary_ecl_depth, "sec_dphase": dsec, "g": r.g_median,
                     "frac_diff_if_agree": (P / Plit - 1) if k == "1" else np.nan,
                     "verdict": VERDICT.get(r.main_id, ("", ""))[0], "verdict_note": VERDICT.get(r.main_id, ("", ""))[1]})
    d = pd.DataFrame(rows).sort_values(["class", "ratio"])
    od.mkdir(parents=True)
    d.to_csv(od / "periods.csv", index=False)
    missing = sorted(set(d.loc[d["class"] != "agree", "main_id"]) - set(VERDICT))
    stale = sorted(set(VERDICT) - set(d.loc[d["class"] != "agree", "main_id"]))
    print("no verdict yet:", missing, "| verdicts not used:", stale)
    dsec_all = (c.derived_secondary_ecl_phase - c.phi_e) % 1
    fl = pd.DataFrame({"id": c.id, "equal_eclipses": (c.derived_secondary_ecl_depth >= EQUAL_DEPTH * c.depth_gaia)
                       & ((dsec_all - 0.5).abs() <= 0.02)})
    fl = fl.merge(d[["id", "P_lit", "lit_bibcode", "class", "verdict", "verdict_note"]], on="id", how="left")
    fl.to_csv(od / "flags.csv", index=False)
    ag = d[d["class"] == "agree"]
    summary = {"n_with_lit": len(d), "classes": d["class"].value_counts().to_dict(), "tol": TOL,
               "agree_median_abs_frac_diff": float(ag.frac_diff_if_agree.abs().median()),
               "agree_best5_abs_frac_diff": sorted(ag.frac_diff_if_agree.abs().round(9).tolist())[:5],
               "agree_with_cent": int(ag.has_cent.sum()), "verdicts": d.verdict.value_counts().to_dict(),
               "n_equal_eclipses_all": int(fl.equal_eclipses.sum()),
               "n_equal_eclipses_no_lit": int((fl.equal_eclipses & fl["class"].isna()).sum())}
    (od / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))

    bad = d[d["class"] != "agree"].reset_index(drop=True)
    print(bad[["main_id", "P", "P_lit", "ratio", "nearest", "dev", "class", "lit_bibcode", "eras", "depth", "sec_depth",
               "sec_dphase"]].to_string())
    idx = gaia_index()
    n = len(bad)
    fig, axs = plt.subplots(n, 2, figsize=(9, 1.6 * n), squeeze=False)
    for i, r in bad.iterrows():
        g = load_gaia(idx, int(r.source_id))
        row = c[c.id == r.id].iloc[0]
        for j, (P, lab) in enumerate(((r.P, "ours"), (r.P_lit, "published"))):
            ax = axs[i, j]
            if g is not None and len(g):
                ph = ((g.g_obs_time.values - row.T0) / P - row.phi_e + 0.25) % 1 - 0.25
                ax.plot(ph, g.g_mag.values, ".", ms=2, color="k")
                ax.invert_yaxis()
            ax.set_title(f"{r.main_id}  {lab} P={P:.4f} d", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(od / "folds.png", dpi=110)

    keep = bad.copy()
    keep["order"] = keep.verdict.map({"G2": 0, "G3": 1, "G1/2": 2, "GX": 3, "L/2": 4, "L": 5, "U": 6})
    lines = [r"\begin{deluxetable*}{llrrcccl}",
             r"\tablecaption{Plate-detected binaries whose period disagrees with the published one.\label{tab:alias}}",
             r"\tablehead{\colhead{Name} & \colhead{Gaia DR4 source\_id} & \colhead{$P$ (d)} &"
             r" \colhead{$P_\mathrm{lit}$ (d)} & \colhead{$P/P_\mathrm{lit}$} & \colhead{$d_2/d_1$} &"
             r" \colhead{Verdict} & \colhead{Ref.}}",
             r"\startdata"]
    for r in keep.sort_values(["order", "ratio"]).itertuples():
        nm = "{" + (r.main_id[3:] if r.main_id.startswith("V* ") else r.main_id) + "}"
        dd = f"{r.sec_depth / r.depth:.2f}" if np.isfinite(r.sec_depth) else r"\nodata"
        lines.append(f"{nm} & {r.source_id} & {r.P:.4f} & {r.P_lit:.4f} & {r.ratio:.3f} & {dd} & {r.verdict} & "
                     f"{r.lit_bibcode.replace('&', chr(92) + '&')} \\\\")
    lines[-1] = lines[-1].rstrip("\\ ")
    lines += [r"\enddata",
              r"\tablecomments{$P$ is the century period, or the plate search period where none was measured. "
              r"$P_\mathrm{lit}$ is the closest published non-Gaia period in SIMBAD, and Ref.\ its ADS bibcode. "
              r"$d_2/d_1$ is the ratio of secondary to primary eclipse depth in Gaia's model. Verdicts, from the Gaia "
              r"DR4 epoch photometry folded at both periods: G2, G3, G1/2, Gaia's period (and so $P$) is 2, 3 or 1/2 "
              r"times the true one; GX, Gaia's period is wrong and the plate detection is suspect; L/2, the published "
              r"period is half the true one (Gaia shows unequal minima half a cycle apart); L, the published period is "
              r"imprecise or wrong; U, undecided.}",
              r"\end{deluxetable*}"]
    tex.write_text("\n".join(lines) + "\n")
    print(tex)


if __name__ == "__main__":
    main()
