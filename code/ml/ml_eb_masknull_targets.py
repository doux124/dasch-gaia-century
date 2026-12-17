import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc

METH = {"paper": ("b", "m"), "plate": ("bp", "mp")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--mtag", default="v1")
    ap.add_argument("--etag", default="v1")
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    mo = od / f"masknull_{a.mtag}"
    fo = mo / f"targets_tc_{a.etag}.csv"
    if fo.exists():
        sys.exit(f"{fo} exists")
    rep = json.loads((mo / f"eval_{a.etag}" / "report.json").read_text())["masked"]["ALL"]
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))], ignore_index=True)
    s = s[s.error.fillna("") == ""]
    tg = t[t.set == "target"].merge(s, on="task")
    out = tg[["id"]].copy()
    for meth, (k1, k2) in METH.items():
        for lab, (u1, u2) in (("", rep[meth]["thr"]), ("_tc", rep[meth]["thr_tc"])):
            p = ((tg[f"z_{k1}"] >= u1) & (tg[f"ns_{k1}"] >= 2)) | ((tg[f"z_{k2}"] >= u2) & (tg[f"ns_{k2}"] >= 2))
            out[f"pass_{meth}{lab}"] = p.values
    assert int(out.pass_paper_tc.sum()) == rep["paper"]["n_pass_tc"]
    assert int(out.pass_plate_tc.sum()) == rep["plate"]["n_pass_tc"]
    out.to_csv(fo, index=False)
    only = out.pass_plate & ~out.pass_paper
    print(json.dumps({
        "n": len(out), "paper": int(out.pass_paper.sum()), "plate": int(out.pass_plate.sum()),
        "paper_tc": int(out.pass_paper_tc.sum()), "plate_tc": int(out.pass_plate_tc.sum()),
        "both_tc": int((out.pass_paper_tc & out.pass_plate_tc).sum()),
        "either_tc": int((out.pass_paper_tc | out.pass_plate_tc).sum()),
        "plate_only_base": int(only.sum()), "plate_only_base_pass_plate_tc": int((only & out.pass_plate_tc).sum()),
        "thr_tc": {m: [round(x, 3) for x in rep[m]["thr_tc"]] for m in METH}}, indent=1))
    print(f"-> {fo}")


if __name__ == "__main__":
    main()
