import argparse
import json
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc
from ml_eb_selfnull_eval import METH, bootstrap_diff, evaluate

THR = {"b": 5.500730646689769, "m": 5.282293566535072, "bp": 8.559973196791514, "mp": 4.774853496664698}


def base(tag):
    od = mc.ML / f"eb_{tag}"
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))], ignore_index=True)
    s = s[s.error.fillna("") == ""]
    d = t.merge(s, on="task", how="inner")
    return d[d.set.isin(["test", "target", "target_null_r", "test_null_r"])].reset_index(drop=True)


def zz(d):
    d = d.copy()
    for k in THR:
        d[f"z_{k}"] = d[f"z_{k}"].replace(-np.inf, np.nan)
        d[f"zz_{k}"] = d[f"z_{k}"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--mtag", default="v1")
    ap.add_argument("--etag", default="v1")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    mo = mc.ML / f"eb_{a.tag}" / f"masknull_{a.mtag}"
    eo = mo / f"eval_{a.etag}"
    if eo.exists():
        sys.exit(f"{eo} exists")
    d0 = base(a.tag)
    m = pd.concat([pd.read_parquet(f) for f in sorted(mo.glob("part_*.parquet"))], ignore_index=True)
    rep = {"n_masked_rows": len(m), "n_masked_errors": int((m.error.fillna("") != "").sum())}
    m = m[m.error.fillna("") == ""]
    nul = d0[d0.set.isin(["target_null_r", "test_null_r"])]
    meta = nul[[c for c in nul.columns if c in ("set", "rep", "id", "sid", "src", "T0", "P0", "phi_e", "dur", "depth",
                                                 "shape", "dtrue", "span", "task")]]
    mm = meta.merge(m, on="task", how="inner")
    rep["n_null_tasks"] = {"unmasked": int(len(nul)), "masked": int(len(mm))}
    keep = set(mm.task)
    d_un = zz(d0[~d0.set.isin(["target_null_r", "test_null_r"]) | d0.task.isin(keep)])
    d_mk = zz(pd.concat([d0[~d0.set.isin(["target_null_r", "test_null_r"])], mm], ignore_index=True))
    tid = d0[d0.set == "target"].id.unique()
    half = {i: ("DEV" if zlib.crc32((i + "|selfnull").encode()) % 2 == 0 else "EVAL") for i in tid}
    ids = {h: {i for i, x in half.items() if x == h} for h in ("DEV", "EVAL")}
    ids["ALL"] = set(tid)
    rep["n_binaries"] = {h: len(v) for h, v in ids.items()}
    tg = d_un[d_un.set == "target"]
    det = set(tg.id[np.logical_or.reduce([(tg[f"z_{k}"] >= THR[k]) & (tg[f"ns_{k}"] >= 2) for k in THR])])
    mk = d_mk[d_mk.set.isin(["target_null_r", "test_null_r"])]
    rep["masked_fraction"] = {s_: float((mk[mk.set == s_].n_masked / (mk[mk.set == s_].n_rows +
                                         mk[mk.set == s_].n_masked)).mean()) for s_ in ("target_null_r", "test_null_r")}
    rows, recs = [], []
    for lab, e in (("unmasked", d_un), ("masked", d_mk)):
        for h in ("DEV", "EVAL", "ALL"):
            r, rc = evaluate(e, ids[h])
            rep.setdefault(lab, {})[h] = r
            recs.append(rc.assign(null=lab, half=h))
            for meth in METH:
                rows.append({"null": lab, "half": h, "method": meth, **{x: r[meth][x] for x in
                             ("n_pass", "far_target", "far_control", "inflation", "n_pass_tc", "rec_tc_mean8")},
                             "lambda1": r[meth]["lambda"][0], "lambda2": r[meth]["lambda"][1]})
        R_c = e[e.set == "test_null_r"]
        R_t = e[e.set == "target_null_r"]
        for meth, (k1, k2) in METH.items():
            f = lambda D: float((((D[f"zz_{k1}"] >= THR[k1]) & (D[f"ns_{k1}"] >= 2)) |
                                 ((D[f"zz_{k2}"] >= THR[k2]) & (D[f"ns_{k2}"] >= 2))).mean())
            fc = f(R_c)
            rep.setdefault(lab, {}).setdefault("split", {})[meth] = {
                "control": fc, "detected": f(R_t[R_t.id.isin(det)]), "undetected": f(R_t[~R_t.id.isin(det)]),
                "infl_detected": f(R_t[R_t.id.isin(det)]) / fc, "infl_undetected": f(R_t[~R_t.id.isin(det)]) / fc}
    rep["n_detected_binaries"] = len(det)
    rep["eval_primary"] = {"plate_n_pass_tc": rep["masked"]["EVAL"]["plate"]["n_pass_tc"],
                           "paper_n_pass_tc": rep["masked"]["EVAL"]["paper"]["n_pass_tc"],
                           "bootstrap": bootstrap_diff(d_mk, d_mk, ids["EVAL"], B=a.boot)}
    rep["all_bootstrap"] = bootstrap_diff(d_mk, d_mk, ids["ALL"], B=a.boot)
    eo.mkdir(parents=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(eo / "table.csv", index=False)
    pd.concat(recs, ignore_index=True).to_csv(eo / "recovery.csv", index=False)
    (eo / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(tab.round(4).to_string())
    print(json.dumps({k: rep[k] for k in ("n_masked_rows", "n_masked_errors", "n_null_tasks", "masked_fraction",
                                          "n_detected_binaries", "eval_primary", "all_bootstrap")}, indent=1))
    print(json.dumps({lab: rep[lab]["split"] for lab in ("unmasked", "masked")}, indent=1))


if __name__ == "__main__":
    main()
