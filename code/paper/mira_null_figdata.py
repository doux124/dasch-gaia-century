import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "search"))
from mira_null_v2 import DATA, PBINS, base_periods
from mira_rank_v2 import reliable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--search-tag", default="v3_2026-12-15")
    ap.add_argument("--sigma", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    od = DATA / "clean" / f"mira_null_{a.tag}"
    out = pathlib.Path(a.out).expanduser()
    for f in ("mira_null_v2.csv", "mira_null_v2.json"):
        if (out / f).exists():
            sys.exit(f"{out / f} exists; outputs are never overwritten")
    rep = json.loads((od / "report.json").read_text())
    df = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("runs_*.parquet"))], ignore_index=True)
    for era in ("early", "late"):
        df[f"rel_{era}"] = reliable(df, era)
    df["rate_dd"] = np.log(df.P_late / df.P_early) / (df.Y_late - df.Y_early)
    nb = df[(df.rate_inj == 0) & np.isclose(df.sigma, a.sigma) & df.rel_early & df.rel_late].copy()
    base = base_periods(a.search_tag)
    for era in ("early", "late"):
        base[f"rel_{era}"] = reliable(base, era)
    real = base[base.rel_early & base.rel_late]
    rs = pd.cut(real.p_gaia, PBINS).value_counts(normalize=True)
    nb["pbin"] = pd.cut(nb.p_gaia, PBINS)
    ns = nb.pbin.value_counts(normalize=True)
    nb["w"] = (rs / ns).reindex(nb.pbin).fillna(0).values
    s = rep["sigma"][str(a.sigma)]
    if len(nb) != s["n_null_both"] or len(real) != rep["n_real_both"]:
        sys.exit(f"counts differ from the report: {len(nb)} vs {s['n_null_both']}, {len(real)} vs {rep['n_real_both']}")
    out.mkdir(parents=True, exist_ok=True)
    nb[["rate_dd", "w"]].to_csv(out / "mira_null_v2.csv", index=False)
    summ = {"tag": a.tag, "sigma": a.sigma, "n_null_both": len(nb), "n_real_both": len(real),
            "paper_threshold": rep["paper_threshold"], "thr99_period_weighted": s["thr99_period_weighted"],
            "thr99_weighted_boot90": s["thr99_weighted_boot90"],
            "expected_false_at_paper_thr": {k: v["expected_false_at_paper_thr"] for k, v in rep["sigma"].items()},
            "expected_false_at_paper_thr_boot90": {k: v["expected_false_at_paper_thr_boot90"]
                                                   for k, v in rep["sigma"].items()},
            "null_rsd": {k: v["null_rsd"] for k, v in rep["sigma"].items()}, "real_rsd": rep["real_rsd"]}
    (out / "mira_null_v2.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
