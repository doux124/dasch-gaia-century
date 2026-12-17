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


def rsd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def three_epoch(r):
    if not (np.isfinite(r.p_early) and np.isfinite(r.p_late)):
        return "n/a"
    s = np.sign(r.rate_gd)
    return "agrees" if (np.sign(r.p_late - r.p_early) == s and np.sign(r.p_gaia - r.p_late) == s) else "mixed"


def plot(r, rank, bl, od):
    c = clean(read_raw(DATA / "lc" / f"{r.id}.csv.gz"), r.ref_mag)
    d = c[c.use & c.det]
    u = c[c.informative]
    fig, ax = plt.subplots(2, 1, figsize=(7, 5.5))
    ax[0].plot(d.year, d.mag, ".", ms=1.5, label=f"detections ({len(d)})")
    ax[0].plot(u.year, u.lim, "v", ms=1.5, color="0.6", label=f"informative upper limits ({len(u)})")
    ax[0].invert_yaxis()
    ax[0].set_ylabel("B (APASS-calibrated)")
    ax[0].legend(fontsize=6)
    ax[0].set_title(f"#{rank} {r.id}  P_gaia {r.p_gaia:.1f} d  P_dasch {r.p_century:.1f} d  "
                    f"rate_gd {r.rate_gd:+.2e}/yr  3-epoch {r.three_epoch}", fontsize=7)
    b = bl[bl.id == r.id]
    for kind, sty in (("over", "o-"), ("indep", "s")):
        bb = b[b.kind == kind]
        ax[1].plot(bb.mid_year, bb.period, sty, ms=3, label=f"20-yr blocks ({kind})")
    for lab, col in (("early", "C2"), ("late", "C3")):
        if np.isfinite(getattr(r, f"p_{lab}")):
            ax[1].plot(getattr(r, f"y_{lab}"), getattr(r, f"p_{lab}"), "D", color=col, ms=5, label=f"DASCH {lab}")
    ax[1].plot(2017, r.p_gaia, "*", color="k", ms=9, label="Gaia DR4")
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
    if (sd / "candidates.csv").exists():
        sys.exit("candidates.csv exists; outputs are never overwritten")
    st = pd.read_parquet(sd / "stars.parquet")
    bl = pd.read_parquet(sd / "blocks.parquet")
    jr = pd.read_parquet(DATA / "clean" / f"mira_jitter_{a.jitter_tag}" / "runs.parquet")
    jr = jr[jr.rate_gd.notna()].copy()
    jq = 1 / np.exp(jr.rate_gd * (2017.0 - jr.y_dasch))
    jr = jr[((1 / jq - 1).abs() < 0.25) & ((jq - 0.75).abs() >= 0.02) & ((jq - 1.25).abs() >= 0.02)]
    ok = st[(st.error == "") & st.rate_gd.notna()].copy()
    q = ok.p_century / ok.p_gaia
    ok["edge"] = (ok.anchor == "gaia") & (((q - 0.75).abs() < 0.02) | ((q - 1.25).abs() < 0.02))
    mira = ok[ok.mira_like & (ok.sat_frac <= 0.5) & ((ok.p_gaia / ok.p_century - 1).abs() < 0.25) & ~ok.edge]
    pop_sd, pop_med = rsd(mira.rate_gd), float(mira.rate_gd.median())
    levels = {}
    for sig, g in jr.groupby("sigma"):
        n0 = g[g.rate_inj == 0].rate_gd
        levels[float(sig)] = {"null_rate_gd_robust_sd": rsd(n0), "null_abs_rate_gd_99": float(n0.abs().quantile(0.99)),
                              "n_null": len(n0)}
    best = min(levels, key=lambda k: abs(levels[k]["null_rate_gd_robust_sd"] - pop_sd))
    thr, null_sd = levels[best]["null_abs_rate_gd_99"], levels[best]["null_rate_gd_robust_sd"]
    rep = {"n_measured": len(ok), "n_edge_hits": int(ok.edge.sum()), "n_mira_like_clean": len(mira), "pop_median_rate_gd": pop_med,
           "pop_robust_sd_rate_gd": pop_sd, "jitter_sigma_chosen": best, "null_robust_sd": null_sd,
           "threshold_abs_rate_gd": thr,
           "levels": {k: v["null_rate_gd_robust_sd"] for k, v in levels.items()}}
    print(json.dumps(rep, indent=1))
    for lab, g in (("Mira-like", mira), ("semiregular", ok[~ok.mira_like & (ok.sat_frac <= 0.5)])):
        print(f"{lab}: n {len(g):,}, rate_gd median {g.rate_gd.median():+.2e}, robust sd {rsd(g.rate_gd):.2e}")
    cand = mira[((mira.rate_gd - pop_med).abs() > thr) & (mira.n_series20 >= 2)].copy()
    cand["three_epoch"] = [three_epoch(r) for r in cand.itertuples()]
    cand["score"] = (cand.rate_gd - pop_med).abs() / null_sd
    cand = cand.sort_values("score", ascending=False).reset_index(drop=True)
    cand.index += 1
    rep["n_candidates"] = len(cand)
    rep["three_epoch_counts"] = cand.three_epoch.value_counts().to_dict()
    rep["sign_counts"] = {"lengthening": int((cand.rate_gd > pop_med).sum()), "shortening": int((cand.rate_gd < pop_med).sum())}
    cols = ["id", "score", "rate_gd", "p_gaia", "p_century", "p_early", "y_early", "p_late", "y_late", "three_epoch",
            "anchor", "n_det", "n_indep", "rate", "sat_frac", "plate_amp", "amp_g_main", "model_g_mean_mag",
            "chemical_type", "n_series20", "ref_mag"]
    cand[cols].round(6).to_csv(sd / "candidates.csv", index_label="rank")
    with open(sd / "rank.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"{len(cand):,} candidates; three-epoch: {rep['three_epoch_counts']}; {rep['sign_counts']}")
    print(cand[cols[:12]].head(25).round(5).to_string())
    od = sd / "diag"
    od.mkdir(exist_ok=True)
    for rank, r in cand.head(a.n_plots).iterrows():
        plot(r, rank, bl, od)
    print(f"-> {sd}")


if __name__ == "__main__":
    main()
