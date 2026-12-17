import argparse
import json
import sys

import numpy as np
import pandas as pd

import ml_common as mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    od = mc.ML / a.out
    if od.exists():
        sys.exit(f"{od} exists")
    rd, pdir = mc.ML / f"rows_{a.rows_tag}", mc.ML / f"plate_{a.plate_tag}"
    st = pd.read_parquet(rd / "stars.parquet")
    gid = dict(zip(st.sid, st.id.str.replace("gdr4_", "", regex=False)))
    tier = dict(zip(st.sid, st.tier))
    train = dict(zip(st.sid, st.train))
    files = sorted(rd.glob("rows_[0-9]*.parquet"))
    od.mkdir(parents=True)
    summ = {"chunks": [], "n_rows": 0}
    for fp in files:
        r = pd.read_parquet(fp, columns=["sid", "jd", "series", "plate", "exp", "det"])
        p = pd.read_parquet(pdir / fp.name.replace("rows_", "pred_"))
        assert len(r) == len(p), fp.name
        assert np.array_equal(np.isnan(p.q16.values), ~r.det.values), f"{fp.name}: detections and q16 disagree"
        ctrl = r.sid.map(tier).values == "D"
        tr = r.sid.map(train).fillna(False).values.astype(bool)
        out = pd.DataFrame({"gaia_dr4_source_id": r.sid.map(gid).astype(np.int64).values, "jd": r.jd.values,
                            "series": r.series.astype(str).values, "plate": r.plate.values, "exp": r.exp.values,
                            "det": r.det.values, "p_faint": p.p_faint.values, "q16": p.q16.values,
                            "q50": p.q50.values, "q84": p.q84.values, "test_half": ctrl & ~tr,
                            "train_half": ctrl & tr})
        fo = od / fp.name.replace("rows_", "pred_keyed_")
        out.to_parquet(fo, index=False)
        summ["chunks"].append({"file": fo.name, "n": len(out), "n_stars": int(r.sid.nunique())})
        summ["n_rows"] += len(out)
        print(fo, len(out), flush=True)
    (od / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
