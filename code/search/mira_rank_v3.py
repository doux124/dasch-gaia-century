import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mira_rank_v2 import DATA, plot, reliable, rsd

KNOWN = {"gdr4_1976303298319464576": "LX Cyg", "gdr4_2161655188947776000": "W Dra"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--jitter-tag", required=True)
    ap.add_argument("--n-plots", type=int, default=50)
    a = ap.parse_args()
    sd = DATA / "search" / f"mira_{a.tag}"
    if (sd / "candidates_v3.csv").exists():
        sys.exit("candidates_v3.csv exists; outputs are never overwritten")
    st = pd.read_parquet(sd / "stars.parquet")
    bl = pd.read_parquet(sd / "blocks.parquet")
    jr = pd.read_parquet(DATA / "clean" / f"mira_jitter_{a.jitter_tag}" / "runs.parquet")
    r2 = json.loads((sd / "rank_v2.json").read_text())
    sig, thr_e, thr_l = r2["jitter_sigma_chosen"], r2["threshold_abs_rate"]["early"], r2["threshold_abs_rate"]["late"]
    med_e, med_l = r2["pop_median"]["early"], r2["pop_median"]["late"]
    for df in (st, jr):
        for era in ("early", "late"):
            df[f"rel_{era}"] = reliable(df, era)
        df["both"] = df.rel_early & df.rel_late
        df["rate_dd"] = np.log(df.P_late / df.P_early) / (df.Y_late - df.Y_early)
    null = jr[(jr.sigma == sig) & (jr.rate_inj == 0) & jr.both].rate_dd
    det = jr[(jr.sigma == sig) & (jr.rate_inj != 0) & jr.both]
    base = st[(st.error == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2) & (st.gaia_rel_err < 0.02)].copy()
    popdd = base.loc[base.both, "rate_dd"]
    med_dd = float(popdd.median())
    if len(null) >= 100:
        thr_dd, how = float(null.abs().quantile(0.99)), "null 99th percentile"
    else:
        thr_dd, how = 3 * rsd(null), "3 x null robust SD (null under 100 runs)"
    power = float((det.rate_dd * np.sign(det.rate_inj) > thr_dd).mean()) if len(det) else np.nan
    rep = {"jitter_sigma": sig, "n_null_both": int(len(null)), "null_rsd_dd": rsd(null), "pop_rsd_dd": rsd(popdd),
           "pop_median_dd": med_dd, "threshold_abs_rate_dd": thr_dd, "threshold_rule": how,
           "power_1e-3_dd": power, "n_both_reliable": int(base.both.sum()),
           "expected_false_ABC": 0.01 * int(base.both.sum())}
    print(json.dumps(rep, indent=1))

    b = base
    beyond_dd = b.both & ((b.rate_dd - med_dd).abs() > thr_dd)
    s = np.sign(b.rate_dd - med_dd)
    lt = b.rate_late - med_l
    cont = np.sign(b.p_gaia - b.P_late) == s
    rev = (lt.abs() > thr_l) & (np.sign(lt) == -s)
    tier = pd.Series("", index=b.index)
    tier[beyond_dd & cont] = "A"
    tier[beyond_dd & ~cont & ~rev] = "B"
    tier[beyond_dd & rev] = "C"
    tier[(tier == "") & b.both & ~beyond_dd & ((b.rate_early - med_e).abs() > thr_e)] = "G"
    one = b.rel_early ^ b.rel_late
    tier[(tier == "") & one & ((b.rel_early & ((b.rate_early - med_e).abs() > thr_e))
                               | (b.rel_late & ((b.rate_late - med_l).abs() > thr_l)))] = "S"
    b["tier"] = tier
    b["known"] = b.id.map(KNOWN).fillna("")
    b["rate_main"] = np.where(b.both, b.rate_dd, np.where(b.rel_early, b.rate_early, b.rate_late))
    b["score"] = np.where(b.tier.isin(["A", "B", "C"]), (b.rate_dd - med_dd).abs() / max(rsd(null), 1e-12),
                          np.where(b.rel_early, (b.rate_early - med_e).abs() / r2["null_robust_sd"]["early"],
                                   (b.rate_late - med_l).abs() / r2["null_robust_sd"]["late"]))
    cand = b[b.tier != ""].copy()
    cand["o"] = cand.tier.map({"A": 0, "B": 1, "C": 2, "G": 3, "S": 4})
    cand = cand.sort_values(["o", "score"], ascending=[True, False]).reset_index(drop=True)
    cand.index += 1
    rep["tier_counts"] = cand.tier.value_counts().to_dict()
    rep["tier_A_signs"] = {"lengthening": int((cand[cand.tier == "A"].rate_dd > 0).sum()),
                           "shortening": int((cand[cand.tier == "A"].rate_dd < 0).sum())}
    rep["known_recovered"] = cand.loc[cand.known != "", ["known", "tier"]].assign(rank=lambda d: d.index).to_dict("records")
    cols = ["id", "known", "tier", "score", "rate_dd", "rate_early", "rate_late", "P_early", "Y_early", "boot_early",
            "P_late", "Y_late", "boot_late", "p_gaia", "gaia_rel_err", "n2_early", "n2_late", "ratio_early",
            "ratio_late", "sat_frac", "plate_amp", "amp_g_main", "model_g_mean_mag", "chemical_type", "n_series20",
            "ref_mag"]
    cand[cols].round(6).to_csv(sd / "candidates_v3.csv", index_label="rank")
    with open(sd / "rank_v3.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"{len(cand):,} candidates; tiers {rep['tier_counts']}; tier A {rep['tier_A_signs']}; known {rep['known_recovered']}")
    show = ["id", "known", "tier", "score", "rate_dd", "P_early", "Y_early", "P_late", "Y_late", "p_gaia", "boot_early", "boot_late"]
    print(cand.loc[cand.tier.isin(["A", "B", "C"]), show].round(5).to_string())
    od = sd / "diag_v3"
    od.mkdir(exist_ok=True)
    for rank, r in cand.head(a.n_plots).iterrows():
        plot(r, rank, bl, od)
    print(f"-> {sd}")


if __name__ == "__main__":
    main()
