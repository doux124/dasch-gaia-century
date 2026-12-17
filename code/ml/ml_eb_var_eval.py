import argparse
import json
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc
from ml_eb_selfnull_eval import bootstrap_diff, evaluate

PLATE = {"P0": ("bp", "mp"), "PJ": ("bp", "mpJ"), "PS": ("bpS", "mpS"), "PJS": ("bpS", "mpJS")}
FIXED = {"F0": ("b", "m"), "FS": ("bS", "mS")}


def frame(v, pset, fset):
    e = v[["task", "set", "id", "depth", "shape", "dtrue", "dur", "n_det_in_true"]].copy()
    for slot, name in zip(("b", "m"), FIXED[fset]):
        e[f"zz_{slot}"] = v[f"z_{name}"].replace(-np.inf, np.nan)
        e[f"ns_{slot}"], e[f"d_{slot}"] = v[f"ns_{name}"], v[f"d_{name}"]
    for slot, name in zip(("bp", "mp"), PLATE[pset]):
        e[f"zz_{slot}"] = v[f"z_{name}"].replace(-np.inf, np.nan)
        e[f"ns_{slot}"], e[f"d_{slot}"] = v[f"ns_{name}"], v[f"d_{name}"]
    return e


def check(v, od):
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))], ignore_index=True)
    m = pd.concat([pd.read_parquet(f) for f in sorted((od / "masknull_v1").glob("part_*.parquet"))],
                  ignore_index=True)
    out = {}
    for lab, ref, sets in (("scan", s, ("test", "target")), ("masknull", m, ("target_null_r", "test_null_r"))):
        x = v[v.set.isin(sets)].merge(ref, on="task", suffixes=("", "_ref"))
        for k in ("b", "m", "bp", "mp"):
            a, b = x[f"z_{k}"].values, x[f"z_{k}_ref"].values
            both = np.isfinite(a) & np.isfinite(b)
            out[f"{lab}_{k}"] = {"n": int(len(x)), "max_abs_diff": float(np.abs(a[both] - b[both]).max()),
                                 "inf_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--vtag", default="v1")
    ap.add_argument("--etag", default="v1")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    vo = od / f"var_{a.vtag}"
    eo = vo / f"eval_{a.etag}"
    if eo.exists():
        sys.exit(f"{eo} exists")
    t = pd.read_parquet(od / "tasks.parquet")
    v = pd.concat([pd.read_parquet(f) for f in sorted(vo.glob("part_*.parquet"))], ignore_index=True)
    rep = {"n_rows": len(v), "n_errors": int((v.error.fillna("") != "").sum())}
    v = v[v.error.fillna("") == ""]
    v = t.drop(columns=[c for c in ("n_det_in_true",) if c in t]).merge(v, on="task", how="inner")
    if "n_det_in_true" not in v:
        v["n_det_in_true"] = np.nan
    rep["check"] = check(v, od)
    rep["n_tasks_by_set"] = v.groupby("set").size().to_dict()
    rep["jitter"] = {s_: {"median_s_jit": float(v[v.set == s_].s_jit.median()),
                          "frac_s_jit_pos": float((v[v.set == s_].s_jit > 0).mean())} for s_ in
                     ("test_null_r", "target_null_r", "target")}
    tid = v[v.set == "target"].id.unique()
    half = {i: ("DEV" if zlib.crc32((i + "|selfnull").encode()) % 2 == 0 else "EVAL") for i in tid}
    ids = {h: {i for i, x in half.items() if x == h} for h in ("DEV", "EVAL")}
    ids["ALL"] = set(tid)
    rep["n_binaries"] = {h: len(x) for h, x in ids.items()}
    rows, recs, res = [], [], {}
    for ps in PLATE:
        for fs in FIXED:
            if (ps != "P0") and (fs != "F0"):
                continue
            e = frame(v, ps, fs)
            for h in ("DEV", "EVAL", "ALL"):
                r, rc = evaluate(e, ids[h])
                for meth, name in (("plate", ps), ("paper", fs)):
                    key = (name, h)
                    if key in res:
                        continue
                    res[key] = r[meth]
                    recs.append(rc[rc.method.str.startswith(meth)].assign(set_name=name, half=h))
                    rows.append({"set": name, "method": meth, "half": h,
                                 **{x: r[meth][x] for x in ("n_pass", "far_target", "far_control", "inflation",
                                                            "n_pass_tc", "rec_tc_mean8")},
                                 "lambda1": r[meth]["lambda"][0], "lambda2": r[meth]["lambda"][1],
                                 "thr1": r[meth]["thr"][0], "thr2": r[meth]["thr"][1]})
    tab = pd.DataFrame(rows)
    order = {n: i for i, n in enumerate(list(PLATE) + list(FIXED))}
    choice = {}
    for meth in ("plate", "paper"):
        dv = tab[(tab.half == "DEV") & (tab.method == meth)].copy()
        dv["order"] = dv.set.map(order)
        dv = dv.sort_values(["n_pass_tc", "rec_tc_mean8", "order"], ascending=[False, False, True])
        choice[meth] = dv.set.iloc[0]
    rep["choice_on_dev"] = choice
    e = frame(v, choice["plate"], choice["paper"])
    r, _ = evaluate(e, ids["EVAL"])
    rep["eval_primary"] = {"plate_set": choice["plate"], "paper_set": choice["paper"],
                           "plate_n_pass_tc": r["plate"]["n_pass_tc"], "paper_n_pass_tc": r["paper"]["n_pass_tc"],
                           "plate_inflation": r["plate"]["inflation"], "paper_inflation": r["paper"]["inflation"],
                           "bootstrap": bootstrap_diff(e, e, ids["EVAL"], B=a.boot)}
    rep["all_chosen"] = {"bootstrap": bootstrap_diff(e, e, ids["ALL"], B=a.boot)}
    rep["table"] = tab.to_dict("records")
    eo.mkdir(parents=True)
    tab.to_csv(eo / "table.csv", index=False)
    pd.concat(recs, ignore_index=True).to_csv(eo / "recovery.csv", index=False)
    (eo / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(tab.round(4).to_string())
    print(json.dumps({k: rep[k] for k in ("n_rows", "n_errors", "check", "jitter", "choice_on_dev", "eval_primary",
                                          "all_chosen")}, indent=1))


if __name__ == "__main__":
    main()
