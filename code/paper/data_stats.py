import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
T = HOME / "dasch" / "targets"
C = HOME / "dasch" / "clean"
OUT = HOME / "paper"
BINS = [0, 11, 12, 13, 14, 15, 16, 17, 30]


def stats(lst, sm):
    m = lst[["id"]].merge(sm, on="id", how="left")
    has = m.n_rows.fillna(0) > 0
    u = has & (m.n_det_good >= 50) & (m.n_decades5 >= 4)
    h = m[has]
    return {"n_targets": len(lst), "n_lc": int(has.sum()), "n_usable": int(u.sum()),
            "exposures": int(h.n_rows.sum()), "raw_detections": int(h.n_raw_det.sum()),
            "clean_detections": int(h.n_det.sum()), "good_detections": int(h.n_det_good.sum()),
            "upper_limits": int(h.n_ul.sum()), "median_exposures": float(h.n_rows.median()),
            "median_good_det_usable": float(m[u].n_det_good.median()),
            "year_min": float(h.year_min.min()), "year_max": float(h.year_max.max()),
            "median_span_usable": float((m[u].year_max - m[u].year_min).median())}, m.assign(usable=u, has=has)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    out, outb = OUT / f"data_stats_{a.tag}.json", OUT / f"usable_by_bmag_{a.tag}.csv"
    if out.exists() or outb.exists():
        sys.exit("outputs exist; they are never overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    sm = pd.read_parquet(C / "summary_v1_2026-12-04.parquet")
    sd = pd.read_parquet(C / "summary_v1_tierD_2026-12-05.parquet")
    res, rows = {}, []
    for t, f, s in (("A1", "tier_a1_2026-12-02.csv", sm), ("A2", "tier_a2_2026-12-02.csv", sm),
                    ("B", "tier_b_2026-12-02.csv", sm), ("D", "tier_d_2026-12-04.csv", sd)):
        r, m = stats(pd.read_csv(T / f), s)
        res[t] = r
        mb = m[m.has & m.apass_b.notna()]
        g = mb.groupby(pd.cut(mb.apass_b, BINS, right=False), observed=False)
        for k, v in g:
            rows.append({"tier": t, "b_lo": k.left, "b_hi": k.right, "n": len(v),
                         "usable_share": float(v.usable.mean()) if len(v) else np.nan})
    tg = {k: sum(res[t][k] for t in ("A1", "A2", "B")) for k in ("n_targets", "n_lc", "n_usable", "exposures",
                                                                  "raw_detections", "good_detections",
                                                                  "upper_limits")}
    res["targets_total"] = tg
    out.write_text(json.dumps(res, indent=1))
    pd.DataFrame(rows).to_csv(outb, index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
