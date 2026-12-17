import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from dasch_clean import clean, read_raw

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
MIN_N, RATIO_MIN, BOOT_MAX = 40, 1.1, 0.01


def rsd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def reliable(df, era):
    return ((df[f"n2_{era}"] >= MIN_N) & ~df[f"edge_{era}"].astype(bool) & (df[f"ratio_{era}"] >= RATIO_MIN)
            & (df[f"boot_{era}"] / df[f"P_{era}"] < BOOT_MAX) & df[f"rate_{era}"].notna())


def plot(r, rank, bl, od):
    c = clean(read_raw(DATA / "lc" / f"{r.id}.csv.gz"), r.ref_mag)
    d = c[c.use & c.det]
    u = c[c.informative]
    fig, ax = plt.subplots(2, 1, figsize=(7, 5.5))
    ax[0].plot(d.year, d.mag, ".", ms=1.5, label=f"detections ({len(d)})")
    ax[0].plot(u.year, u.lim, "v", ms=1.5, color="0.6", label=f"informative upper limits ({len(u)})")
    ax[0].axvspan(1953, 1968, color="0.92")
    ax[0].invert_yaxis()
    ax[0].set_ylabel("B (APASS-calibrated)")
    ax[0].legend(fontsize=6)
    ax[0].set_title(f"#{rank} tier {r.tier} {r.id}  P early {r.P_early:.1f}  late {r.P_late:.1f}  Gaia {r.p_gaia:.1f} d"
                    f"  rate {r.rate_main:+.2e}/yr", fontsize=7)
    b = bl[(bl.id == r.id) & (bl.kind == "over")]
    ax[1].plot(b.mid_year, b.period, "o-", ms=3, color="0.6", label="20-yr blocks (overlapping)")
    for era, col in (("early", "C2"), ("late", "C3")):
        p, y, s = getattr(r, f"P_{era}"), getattr(r, f"Y_{era}"), getattr(r, f"boot_{era}")
        if np.isfinite(p):
            ok = getattr(r, f"rel_{era}")
            ax[1].errorbar(y, p, yerr=s, fmt="D" if ok else "x", color=col, ms=6,
                           label=f"DASCH {era} ({'reliable' if ok else 'unreliable'})")
    ax[1].errorbar(2017, r.p_gaia, yerr=r.p_gaia * r.gaia_rel_err, fmt="*", color="k", ms=10, label="Gaia DR4")
    ax[1].set_xlabel("year")
    ax[1].set_ylabel("period (d)")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(od / f"{rank:03d}_{r.id}.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--jitter-tag", required=True)
    ap.add_argument("--n-plots", type=int, default=50)
    a = ap.parse_args()
    sd = DATA / "search" / f"mira_{a.tag}"
    if (sd / "candidates_v2.csv").exists():
        sys.exit("candidates_v2.csv exists; outputs are never overwritten")
    st = pd.read_parquet(sd / "stars.parquet")
    bl = pd.read_parquet(sd / "blocks.parquet")
    jr = pd.read_parquet(DATA / "clean" / f"mira_jitter_{a.jitter_tag}" / "runs.parquet")

    for era in ("early", "late"):
        st[f"rel_{era}"] = reliable(st, era)
        jr[f"rel_{era}"] = reliable(jr, era)
    base = st[(st.error == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2) & (st.gaia_rel_err < 0.02)].copy()
    pop = {era: base.loc[base[f"rel_{era}"], f"rate_{era}"] for era in ("early", "late")}
    med = {era: float(pop[era].median()) for era in pop}
    levels = {}
    for sig, g in jr[jr.rate_inj == 0].groupby("sigma"):
        levels[float(sig)] = {era: {"n": int(g[f"rel_{era}"].sum()), "rsd": rsd(g.loc[g[f"rel_{era}"], f"rate_{era}"]),
                                    "q99": float(g.loc[g[f"rel_{era}"], f"rate_{era}"].abs().quantile(0.99))}
                              for era in ("early", "late")}
    best = min(levels, key=lambda k: abs(levels[k]["early"]["rsd"] - rsd(pop["early"])))
    thr = {era: levels[best][era]["q99"] for era in ("early", "late")}
    nsd = {era: levels[best][era]["rsd"] for era in ("early", "late")}
    det = jr[(jr.sigma == best) & (jr.rate_inj != 0)]
    power = {era: float(((det[f"rate_{era}"] * np.sign(det.rate_inj) > thr[era]) & det[f"rel_{era}"]).sum()
                        / max(det[f"rel_{era}"].sum(), 1)) for era in ("early", "late")}
    rep = {"n_base": len(base), "n_reliable": {e: int(base[f"rel_{e}"].sum()) for e in ("early", "late")},
           "pop_median": med, "pop_robust_sd": {e: rsd(pop[e]) for e in pop}, "jitter_sigma_chosen": best,
           "null_robust_sd": nsd, "threshold_abs_rate": thr, "power_1e-3_at_threshold": power,
           "null_by_level": levels}
    print(json.dumps({k: v for k, v in rep.items() if k != "null_by_level"}, indent=1))

    b = base
    beyond_e = b.rel_early & ((b.rate_early - med["early"]).abs() > thr["early"])
    beyond_l = b.rel_late & ((b.rate_late - med["late"]).abs() > thr["late"])
    both = b.rel_early & b.rel_late
    between = (np.sign(b.P_late - b.P_early) == np.sign(b.p_gaia - b.P_early)) & \
              (np.sign(b.p_gaia - b.P_late) == np.sign(b.p_gaia - b.P_early))
    same = np.sign(b.rate_early - med["early"]) == np.sign(b.rate_late - med["late"])
    tier = pd.Series("", index=b.index)
    tier[both & beyond_e & beyond_l & same] = "1"
    tier[(tier == "") & both & beyond_e & between] = "2"
    tier[(tier == "") & both & beyond_e & ~between] = "X"
    tier[(tier == "") & ~both & ((b.rel_early & beyond_e) | (b.rel_late & ~b.rel_early & beyond_l))] = "3"
    b["tier"] = tier
    b["rate_main"] = np.where(b.rel_early, b.rate_early, b.rate_late)
    b["score"] = np.where(b.rel_early, (b.rate_early - med["early"]).abs() / nsd["early"],
                          (b.rate_late - med["late"]).abs() / nsd["late"])
    cand = b[b.tier != ""].copy()
    cand["tier_order"] = cand.tier.map({"1": 0, "2": 1, "3": 2, "X": 3})
    cand = cand.sort_values(["tier_order", "score"], ascending=[True, False]).reset_index(drop=True)
    cand.index += 1
    rep["tier_counts"] = cand.tier.value_counts().to_dict()
    rep["sign_counts_tier12"] = {"lengthening": int((cand[cand.tier.isin(["1", "2"])].rate_main > 0).sum()),
                                 "shortening": int((cand[cand.tier.isin(["1", "2"])].rate_main < 0).sum())}
    cols = ["id", "tier", "score", "rate_main", "rate_early", "rate_late", "P_early", "Y_early", "boot_early",
            "ratio_early", "P_late", "Y_late", "boot_late", "ratio_late", "p_gaia", "gaia_rel_err", "n_det",
            "n2_early", "n2_late", "sat_frac", "plate_amp", "amp_g_main", "model_g_mean_mag", "chemical_type",
            "n_series20", "ref_mag"]
    cand[cols].round(6).to_csv(sd / "candidates_v2.csv", index_label="rank")
    with open(sd / "rank_v2.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"{len(cand):,} candidates; tiers {rep['tier_counts']}; tiers 1-2 {rep['sign_counts_tier12']}")
    print(cand[cols[:16]].head(30).round(5).to_string())
    od = sd / "diag_v2"
    od.mkdir(exist_ok=True)
    for rank, r in cand.head(a.n_plots).iterrows():
        plot(r, rank, bl, od)
    print(f"-> {sd}")


if __name__ == "__main__":
    main()
