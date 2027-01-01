import argparse
import hashlib
import json
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ml_common as mc

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

VARIANTS = ("V0", "V1", "V2", "V3")
METH = {"paper": ("b", "m"), "plate": ("bp", "mp")}
LAMS = np.linspace(1.0, 4.0, 601)


def load(tag, stag):
    od = mc.ML / f"eb_{tag}"
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))], ignore_index=True)
    s = s[s.error.fillna("") == ""]
    d = t.merge(s, on="task", how="inner")
    d = d[d.set.isin(["test", "target", "target_null_r", "test_null_r"])]
    sn = pd.concat([pd.read_parquet(f) for f in sorted((od / f"selfnull_{stag}").glob("part_*.parquet"))],
                   ignore_index=True)
    sn = sn[sn.error.fillna("") == ""].drop(columns="error")
    d = d.merge(sn, on="task", how="left")
    for c in [c for c in d.columns if c.startswith("z_")]:
        d[c] = d[c].replace(-np.inf, np.nan)
    return d


def check_w0(d):
    out = {}
    for k in ("b", "m", "bp", "mp"):
        ok = d[f"z_{k}"].notna() & d[f"w0_{k}"].notna()
        dz = (d.loc[ok, f"z_{k}"] - d.loc[ok, f"w0_{k}"]).abs()
        out[k] = {"n": int(ok.sum()), "max_abs_diff": float(dz.max()), "frac_within_1e-6": float((dz < 1e-6).mean()),
                  "n_missing_selfnull": int(d[f"z_{k}"].notna().sum() - d[f"mad_{k}"].notna().sum())}
    return out


def variant(d, v):
    e = d.copy()
    for k in ("b", "m", "bp", "mp"):
        z = d[f"z_{k}"]
        mad = np.fmax(1.0, d[f"mad_{k}"].fillna(1.0))
        s68 = np.fmax(1.0, ((d[f"q84_{k}"] - d[f"q16_{k}"]) / 2).fillna(1.0))
        if v == "V0":
            e[f"zz_{k}"] = z
        elif v == "V1":
            e[f"zz_{k}"] = z / mad
        elif v == "V2":
            e[f"zz_{k}"] = z / s68
        elif v == "V3":
            e[f"zz_{k}"] = (z - d[f"q50_{k}"].fillna(0.0)) / mad
    return e


def rule_pass(d, k1, k2, t1, t2):
    return (d[f"zz_{k1}"] >= t1) & (d[f"ns_{k1}"] >= 2), (d[f"zz_{k2}"] >= t2) & (d[f"ns_{k2}"] >= 2)


def rule_thresholds(null, k1, k2, q=0.995):
    t1 = float(np.nanquantile(null[f"zz_{k1}"].where(null[f"ns_{k1}"] >= 2, -np.inf), q))
    t2 = float(np.nanquantile(null[f"zz_{k2}"].where(null[f"ns_{k2}"] >= 2, -np.inf), q))
    return t1, t2


def loc_ok(d, k):
    return np.abs(d[f"d_{k}"] - d.dtrue) <= d.dur / 2


def recovery_table(inj, rec, method):
    inj = inj.assign(rec=rec.values, nb=pd.cut(inj.n_det_in_true, [-1, 4, 9, 19, 39, 10 ** 6],
                                               labels=["0-4", "5-9", "10-19", "20-39", "40+"]))
    a = inj.groupby(["shape", "depth"]).rec.mean().rename("all")
    b = inj.pivot_table(index=["shape", "depth"], columns="nb", values="rec", aggfunc="mean", observed=False)
    out = pd.concat([a, b], axis=1).reset_index()
    out.insert(0, "method", method)
    return out


def lmax(D, k, t):
    z = D[f"zz_{k}"].values
    ok = (D[f"ns_{k}"].values >= 2) & np.isfinite(z)
    return np.where(ok, z / t, 0.0)


def lam_from(lm_t, w_t, goal):
    far = np.array([(w_t * (lm_t >= L)).sum() / w_t.sum() for L in LAMS])
    ok = np.nonzero(far <= goal)[0]
    return float(LAMS[ok[0]]) if len(ok) else float(LAMS[-1])


def evaluate(e, half_ids, thr_cache=None):
    test = e[e.set == "test"]
    null_all, inj_all = test[test.depth == 0], test[test.depth > 0]
    tt = e[(e.set == "target") & e.id.isin(half_ids)]
    R_t = e[(e.set == "target_null_r") & e.id.isin(half_ids)]
    R_c = e[e.set == "test_null_r"]
    res, recs = {}, []
    for meth, (k1, k2) in METH.items():
        t1, t2 = rule_thresholds(null_all, k1, k2)
        p1, p2 = rule_pass(inj_all, k1, k2, t1, t2)
        rec = (p1 & loc_ok(inj_all, k1)) | (p2 & loc_ok(inj_all, k2))
        recs.append(recovery_table(inj_all, rec, meth))
        q1, q2 = rule_pass(tt, k1, k2, t1, t2)
        out = {"thr": [t1, t2], "n_pass": int((q1 | q2).sum())}
        far = {}
        for lab, D_ in (("target", R_t), ("control", R_c)):
            a1, a2 = rule_pass(D_, k1, k2, t1, t2)
            far[lab] = float((a1 | a2).mean())
        out["far_target"], out["far_control"] = far["target"], far["control"]
        out["inflation"] = far["target"] / max(far["control"], 1e-9)
        fac = []
        for k, tk in ((k1, t1), (k2, t2)):
            goal = float(((R_c[f"zz_{k}"] >= tk) & (R_c[f"ns_{k}"] >= 2)).mean())
            fac.append(lam_from(lmax(R_t, k, tk), np.ones(len(R_t)), goal))
        out["lambda"] = fac
        u1, u2 = t1 * fac[0], t2 * fac[1]
        out["thr_tc"] = [u1, u2]
        q1, q2 = rule_pass(tt, k1, k2, u1, u2)
        out["n_pass_tc"] = int((q1 | q2).sum())
        p1, p2 = rule_pass(inj_all, k1, k2, u1, u2)
        rec = (p1 & loc_ok(inj_all, k1)) | (p2 & loc_ok(inj_all, k2))
        r_tc = recovery_table(inj_all, rec, f"{meth}_tc")
        recs.append(r_tc)
        out["rec_tc_mean8"] = float(r_tc["all"].mean())
        out["rec_tc_all"] = {f"{s}_{dp}": round(float(v), 3) for s, dp, v in zip(r_tc["shape"], r_tc.depth, r_tc["all"])}
        res[meth] = out
    res["n_targets"], res["n_target_nulls"] = len(tt), len(R_t)
    return res, pd.concat(recs, ignore_index=True)


def bootstrap_diff(e_plate, e_paper, ids, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(ids))
    pre = {}
    for meth, e in (("plate", e_plate), ("paper", e_paper)):
        k1, k2 = METH[meth]
        test = e[e.set == "test"]
        null_all = test[test.depth == 0]
        t1, t2 = rule_thresholds(null_all, k1, k2)
        R_c = e[e.set == "test_null_r"]
        goals = [float(((R_c[f"zz_{k}"] >= tk) & (R_c[f"ns_{k}"] >= 2)).mean()) for k, tk in ((k1, t1), (k2, t2))]
        R_t = e[(e.set == "target_null_r") & e.id.isin(ids)]
        tt = e[(e.set == "target") & e.id.isin(ids)].set_index("id").reindex(ids)
        pre[meth] = {"ids_null": R_t.id.values, "lm": [lmax(R_t, k1, t1), lmax(R_t, k2, t2)], "goals": goals,
                     "lm_t": [lmax(tt.reset_index(), k1, t1), lmax(tt.reset_index(), k2, t2)]}
    pos = {i: j for j, i in enumerate(ids)}
    diffs, npl, npa = [], [], []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        n_tc = {}
        for meth in ("plate", "paper"):
            P = pre[meth]
            w_null = cnt[[pos[i] for i in P["ids_null"]]].astype(float)
            fac = [lam_from(P["lm"][j], w_null, P["goals"][j]) if w_null.sum() > 0 else 1.0 for j in (0, 1)]
            passed = (P["lm_t"][0] >= fac[0]) | (P["lm_t"][1] >= fac[1])
            n_tc[meth] = float((cnt * passed).sum())
        diffs.append(n_tc["plate"] - n_tc["paper"])
        npl.append(n_tc["plate"])
        npa.append(n_tc["paper"])
    q = lambda a: [float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))]
    return {"B": B, "diff_90": q(diffs), "plate_90": q(npl), "paper_90": q(npa),
            "p_diff_le_0": float(np.mean(np.array(diffs) <= 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--stag", default="v1")
    ap.add_argument("--etag", default="v1")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    eo = mc.ML / f"eb_{a.tag}" / f"selfnull_{a.stag}" / f"eval_{a.etag}"
    if eo.exists():
        sys.exit(f"{eo} exists")
    d = load(a.tag, a.stag)
    rep = {"w0_check": check_w0(d)}
    tid = d[d.set == "target"].id.unique()
    half = {i: ("DEV" if zlib.crc32((i + "|selfnull").encode()) % 2 == 0 else "EVAL") for i in tid}
    ids = {h: {i for i, x in half.items() if x == h} for h in ("DEV", "EVAL")}
    ids["ALL"] = set(tid)
    rep["n_binaries"] = {h: len(v) for h, v in ids.items()}
    rows, E, recs = [], {}, []
    for v in VARIANTS:
        E[v] = variant(d, v)
        for h in ("DEV", "EVAL", "ALL"):
            r, rc = evaluate(E[v], ids[h])
            rep.setdefault(v, {})[h] = r
            recs.append(rc.assign(variant=v, half=h))
            for meth in METH:
                rows.append({"variant": v, "half": h, "method": meth, **{x: r[meth][x] for x in
                             ("n_pass", "inflation", "n_pass_tc", "rec_tc_mean8")}, "lambda1": r[meth]["lambda"][0],
                             "lambda2": r[meth]["lambda"][1]})
    tab = pd.DataFrame(rows)
    choice = {}
    for meth in METH:
        dv = tab[(tab.half == "DEV") & (tab.method == meth)].copy()
        dv["order"] = dv.variant.map({v: i for i, v in enumerate(VARIANTS)})
        dv = dv.sort_values(["n_pass_tc", "rec_tc_mean8", "order"], ascending=[False, False, True])
        choice[meth] = dv.variant.iloc[0]
    rep["choice_on_dev"] = choice
    ev = {m: rep[choice[m]]["EVAL"][m] for m in METH}
    rep["eval_confirmatory"] = {
        "plate_variant": choice["plate"], "paper_variant": choice["paper"],
        "plate_n_pass_tc": ev["plate"]["n_pass_tc"], "paper_n_pass_tc": ev["paper"]["n_pass_tc"],
        "plate_inflation": ev["plate"]["inflation"], "paper_inflation": ev["paper"]["inflation"],
        "bootstrap": bootstrap_diff(E[choice["plate"]], E[choice["paper"]], ids["EVAL"], B=a.boot)}
    eo.mkdir(parents=True)
    tab.to_csv(eo / "variants.csv", index=False)
    pd.concat(recs, ignore_index=True).to_csv(eo / "recovery.csv", index=False)
    (eo / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(tab.round(3).to_string())
    print(json.dumps({k: rep[k] for k in ("w0_check", "n_binaries", "choice_on_dev", "eval_confirmatory")}, indent=1))


if __name__ == "__main__":
    main()
