import argparse
import hashlib
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import ml_common as mc

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

FAR = 0.01
PAPER_THR = mc.paper_thr()


def load(od):
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))], ignore_index=True)
    s = s[s.error.fillna("") == ""]
    d = t.merge(s, on="task", how="inner").set_index("task", drop=False)
    P, Fo, ids = [], [], []
    for f in sorted(od.glob("prof_*.npz")):
        z = np.load(f)
        ids.append(z["task"]), P.append(z["prof"]), Fo.append(z["fold"])
    ids = np.concatenate(ids)
    order = pd.Series(np.arange(len(ids)), index=ids)
    pos = order.reindex(d.task.values).values
    keep = ~np.isnan(pos)
    d = d[keep]
    pos = pos[keep].astype(int)
    prof = np.concatenate(P)
    P.clear()
    prof = prof[pos].astype(np.float32)
    fold = np.concatenate(Fo)[pos].astype(np.float32)
    for c in [c for c in d.columns if c.startswith(("z_", "z2_"))]:
        d[c] = d[c].replace(-np.inf, np.nan)
    return d, prof, fold


def features(d, fold):
    f = pd.DataFrame(index=d.index)
    for k in ("b", "m", "bp", "mp"):
        f[f"z_{k}"], f[f"z2_{k}"], f[f"n_{k}"], f[f"ns_{k}"] = d[f"z_{k}"], d[f"z2_{k}"], d[f"n_{k}"], d[f"ns_{k}"]
        f[f"gap_{k}"] = d[f"z_{k}"] - d[f"z2_{k}"]
    for c in ("k_b", "k_bp", "off_m", "off_mp", "faint_rate", "mean_p", "mad_s", "kappa", "n_rows", "n_cov",
              "n_det", "n_trials", "dur"):
        f[c] = d[c]
    f["logP"] = np.log10(d.P0)
    f["log_cycles"] = np.log10(d.D_days / d.P0)
    for a_, b_ in (("b", "bp"), ("m", "mp"), ("bp", "mp"), ("b", "m")):
        f[f"agree_{a_}_{b_}"] = np.abs(d[f"d_{a_}"] - d[f"d_{b_}"]) / d.dur
    c = fold.shape[2] // 2
    for ch, lab in ((0, "fc_n"), (1, "fc_faint"), (2, "fc_ndet"), (3, "fc_off")):
        f[f"{lab}_in"] = fold[:, ch, c - 1:c + 1].sum(1) if ch in (0, 2) else fold[:, ch, c - 1:c + 1].mean(1)
        f[f"{lab}_wing"] = fold[:, ch, [c - 4, c - 3, c + 2, c + 3]].mean(1)
    return f


def rule_pass(d, k1, k2, t1, t2):
    p1 = (d[f"z_{k1}"] >= t1) & (d[f"ns_{k1}"] >= 2)
    p2 = (d[f"z_{k2}"] >= t2) & (d[f"ns_{k2}"] >= 2)
    return p1, p2


def rule_thresholds(null, k1, k2, q=0.995):
    t1 = float(np.nanquantile(null[f"z_{k1}"].where(null[f"ns_{k1}"] >= 2, -np.inf), q))
    t2 = float(np.nanquantile(null[f"z_{k2}"].where(null[f"ns_{k2}"] >= 2, -np.inf), q))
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


def cnn_inputs(prof, fold, X, mu=None, sd=None):
    import torch
    sl = lambda a: np.sign(a) * np.log1p(np.abs(a))
    p = prof
    for i in range(0, len(p), 20000):
        p[i:i + 20000] = sl(np.nan_to_num(p[i:i + 20000], nan=0.0, posinf=0.0, neginf=0.0))
    fo = fold.copy()
    fo[:, [0, 2]] = np.log1p(fo[:, [0, 2]])
    fo[:, [1, 3]] = sl(fo[:, [1, 3]])
    Xv = X.to_numpy(np.float32)
    miss = np.isnan(Xv)
    if mu is None:
        mu, sd = np.nanmean(Xv, 0), np.nanstd(Xv, 0) + 1e-6
    Xv = np.where(miss, 0.0, (Xv - mu) / sd)
    Xv = np.clip(np.concatenate([Xv, miss.astype(np.float32)], 1), -10, 10)
    return (torch.from_numpy(p), torch.from_numpy(np.ascontiguousarray(fo, np.float32)),
            torch.from_numpy(np.ascontiguousarray(Xv, np.float32))), mu, sd


def make_net(nx):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Sequential(nn.Conv1d(4, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                                   nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                                   nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveMaxPool1d(8), nn.Flatten())
            self.f = nn.Sequential(nn.Conv1d(4, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 16, 3, padding=1),
                                   nn.ReLU(), nn.Flatten())
            self.x = nn.Sequential(nn.Linear(nx, 64), nn.ReLU())
            self.h = nn.Sequential(nn.Linear(256 + 16 * 24 + 64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

        def forward(self, p, f, x):
            import torch
            return self.h(torch.cat([self.p(p), self.f(f), self.x(x)], 1)).squeeze(1)
    return Net()


def train_cnn(tr, va, ytr, yva, od, seed=SEED):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    net = make_net(tr[2].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = torch.nn.BCEWithLogitsLoss()
    yt, yv = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    best, bad, state = np.inf, 0, None
    n = len(yt)
    for ep in range(40):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            loss = lossf(net(tr[0][b], tr[1][b], tr[2][b]), yt[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(predict_cnn(net, va, raw=True), yv))
        print(f"  cnn epoch {ep}: val loss {vl:.4f}", flush=True)
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(state)
    torch.save(state, od / "cnn.pt")
    return net


def predict_cnn(net, X, raw=False):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X[0]), 4096):
            out.append(net(X[0][i:i + 4096], X[1][i:i + 4096], X[2][i:i + 4096]))
    o = torch.cat(out)
    return o if raw else o.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--ltag", default="v1")
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    lo = od / f"learn_{a.ltag}"
    if lo.exists():
        sys.exit(f"{lo} exists")
    lo.mkdir()
    d, prof, fold = load(od)
    X = features(d, fold)
    rep = {"n_tasks": d.groupby("set").size().to_dict()}

    test = d[d.set == "test"]
    null_all = test[test.depth == 0]
    inj_all = test[test.depth > 0]

    n0, i0 = null_all[null_all.rep == 0], inj_all[(inj_all.rep == 0) & (inj_all["shape"] == "box")]
    tb0, tm0 = rule_thresholds(n0, "b", "m")
    p1, p2 = rule_pass(i0, "b", "m", PAPER_THR["b"], PAPER_THR["m"])
    rec0 = (p1 & loc_ok(i0, "b")) | (p2 & loc_ok(i0, "m"))
    rep["reproduce_table2"] = {"thr_recomputed_rep0": [tb0, tm0], "thr_paper": [PAPER_THR["b"], PAPER_THR["m"]],
                               "n_null_rep0": len(n0),
                               "recovery_by_depth_paper_thr": rec0.groupby(i0.depth).mean().round(3).to_dict()}

    thr = {}
    recs = []
    for meth, k1, k2 in (("paper", "b", "m"), ("plate", "bp", "mp")):
        t1, t2 = rule_thresholds(null_all, k1, k2)
        thr[meth] = (t1, t2)
        pn1, pn2 = rule_pass(null_all, k1, k2, t1, t2)
        p1, p2 = rule_pass(inj_all, k1, k2, t1, t2)
        rec = (p1 & loc_ok(inj_all, k1)) | (p2 & loc_ok(inj_all, k2))
        recs.append(recovery_table(inj_all, rec, meth))
        rep[meth] = {"thr": [t1, t2], "null_far": float((pn1 | pn2).mean())}

    def located(dd):
        rb = dd.z_bp / thr["plate"][0]
        rm = dd.z_mp / thr["plate"][1]
        use_b = rb.fillna(-9) >= rm.fillna(-9)
        dl = np.where(use_b, dd.d_bp, dd.d_mp)
        ns = np.where(use_b, dd.ns_bp, dd.ns_mp)
        return dl, ns
    d["d_loc"], d["ns_loc"] = located(d)

    tr = d[d.set == "train"]
    rng = np.random.default_rng(SEED)
    ids = tr.id.unique()
    va_ids = set(rng.choice(ids, int(0.2 * len(ids)), replace=False))
    m_va = tr.id.isin(va_ids).values
    ytr = (tr.depth > 0).astype(int).values
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED, verbose=-1,
                  num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    Xtr = X.loc[tr.index]
    d1 = lgb.Dataset(Xtr[~m_va], ytr[~m_va])
    d2 = lgb.Dataset(Xtr[m_va], ytr[m_va], reference=d1)
    gbm = lgb.train(params, d1, 5000, valid_sets=[d2], callbacks=[lgb.early_stopping(200), lgb.log_evaluation(500)])
    gbm.save_model(str(lo / "gbm.txt"))
    d["s_gbm"] = gbm.predict(X, num_iteration=gbm.best_iteration)
    imp = pd.Series(gbm.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    rep["gbm_importance_top"] = (imp / imp.sum()).round(4).head(20).to_dict()

    itr = np.where(d.set.values == "train")[0]
    Xall, mu, sd = cnn_inputs(prof, fold, X)
    sub = lambda T, ix: tuple(x[ix] for x in T)
    net = train_cnn(sub(Xall, itr[~m_va]), sub(Xall, itr[m_va]), ytr[~m_va], ytr[m_va], lo)
    net.eval()
    d["s_cnn"] = 1 / (1 + np.exp(-predict_cnn(net, Xall)))

    test = d[d.set == "test"]
    null_all, inj_all = test[test.depth == 0], test[test.depth > 0]
    for meth in ("gbm", "cnn"):
        sc = f"s_{meth}"
        t = float(np.nanquantile(null_all[sc].where(null_all.ns_loc >= 2, -np.inf), 1 - FAR))
        thr[meth] = (t,)
        rec = (inj_all[sc] >= t) & (inj_all.ns_loc >= 2) & (np.abs(inj_all.d_loc - inj_all.dtrue) <= inj_all.dur / 2)
        recs.append(recovery_table(inj_all, rec, meth))
        rep[meth] = {"thr": t, "null_far": float(((null_all[sc] >= t) & (null_all.ns_loc >= 2)).mean())}
    R = pd.concat(recs, ignore_index=True)
    R.to_csv(lo / "recovery.csv", index=False)
    rep["recovery_all"] = {m: g.set_index(["shape", "depth"])["all"].round(3).to_dict() for m, g in R.groupby("method")}
    rep["recovery_all"] = {m: {f"{k[0]}_{k[1]}": v for k, v in x.items()} for m, x in rep["recovery_all"].items()}

    T = d[d.set.isin(["target", "target_null"])].copy()
    for meth, (k1, k2) in (("paper", ("b", "m")), ("plate", ("bp", "mp"))):
        p1, p2 = rule_pass(T, k1, k2, *thr[meth])
        T[f"pass_{meth}"] = p1 | p2
    p1, p2 = rule_pass(T, "b", "m", PAPER_THR["b"], PAPER_THR["m"])
    T["pass_paper_thr"] = p1 | p2
    for meth in ("gbm", "cnn"):
        T[f"pass_{meth}"] = (T[f"s_{meth}"] >= thr[meth][0]) & (T.ns_loc >= 2)
    eb1 = pd.read_parquet(mc.DATA / "search" / "eb_v1_2026-12-06" / "stars.parquet")
    eb1["pass_v1"] = eb1.pass_b | eb1.pass_m
    tt = T[T.set == "target"].merge(eb1[["id", "z_b", "z_m", "pass_v1", "depth_gaia"]].rename(
        columns={"z_b": "z_b_v1", "z_m": "z_m_v1"}), on="id", how="left")
    rep["targets"] = {
        "n": len(tt),
        "classic_scores_equal_eb_v1": {"z_b": float(np.mean(np.isclose(tt.z_b, tt.z_b_v1, atol=1e-6, equal_nan=True))),
                                       "z_m": float(np.mean(np.isclose(tt.z_m, tt.z_m_v1, atol=1e-6, equal_nan=True)))},
        "n_pass_v1": int(tt.pass_v1.sum()), "n_pass_paper_thr": int(tt.pass_paper_thr.sum()),
        **{f"n_pass_{m}": int(tt[f"pass_{m}"].sum()) for m in ("paper", "plate", "gbm", "cnn")},
        **{f"n_new_vs_v1_{m}": int((tt[f"pass_{m}"] & ~tt.pass_v1.fillna(False)).sum()) for m in ("plate", "gbm", "cnn")},
        **{f"n_lost_vs_v1_{m}": int((~tt[f"pass_{m}"] & tt.pass_v1.fillna(False)).sum()) for m in ("plate", "gbm", "cnn")},
    }
    tn = T[T.set == "target_null"]
    rep["on_target_null_far"] = {m: float(tn[f"pass_{m}"].mean()) for m in ("paper_thr", "paper", "plate", "gbm", "cnn")}
    rep["on_target_null_n"] = len(tn)
    neither = set(tt.id[~tt.pass_paper & ~tt.pass_plate])
    tnn = tn[tn.id.isin(neither)]
    rep["on_target_null_far_neither"] = {"n": len(tnn), **{m: float(tnn[f"pass_{m}"].mean())
                                                         for m in ("paper", "plate", "gbm", "cnn")}}
    for k in ("b", "m", "bp", "mp"):
        tk = thr["paper"][0 if k == "b" else 1] if k in ("b", "m") else thr["plate"][0 if k == "bp" else 1]
        rep["on_target_null_far_neither"][f"score_{k}"] = float(((tnn[f"z_{k}"] >= tk) & (tnn[f"ns_{k}"] >= 2)).mean())
    R_t, R_c = d[d.set == "target_null_r"], d[d.set == "test_null_r"]
    rr = {"n_target": len(R_t), "n_control": len(R_c)}
    lam = {}
    for meth, (k1, k2) in (("paper", ("b", "m")), ("plate", ("bp", "mp"))):
        t1, t2 = thr[meth]
        out_m = {}
        for lab, D_ in (("target", R_t), ("control", R_c)):
            p1, p2 = rule_pass(D_, k1, k2, t1, t2)
            out_m[lab] = {"far": float((p1 | p2).mean()), f"far_{k1}": float(p1.mean()), f"far_{k2}": float(p2.mean())}
        out_m["inflation"] = out_m["target"]["far"] / max(out_m["control"]["far"], 1e-9)
        fac = []
        for j, k in enumerate((k1, k2)):
            tk = (t1, t2)[j]
            goal = float(((R_c[f"z_{k}"] >= tk) & (R_c[f"ns_{k}"] >= 2)).mean())
            lams = np.linspace(1.0, 4.0, 601)
            far_t = [float(((R_t[f"z_{k}"] >= tk * L) & (R_t[f"ns_{k}"] >= 2)).mean()) for L in lams]
            ok = [L for L, f_ in zip(lams, far_t) if f_ <= goal]
            fac.append(float(ok[0]) if ok else float(lams[-1]))
        lam[meth] = fac
        out_m["lambda"] = fac
        out_m["thr_target_calibrated"] = [t1 * fac[0], t2 * fac[1]]
        rr[meth] = out_m
    rep["restricted_nulls"] = rr
    recs_tc = []
    for meth, (k1, k2) in (("paper", ("b", "m")), ("plate", ("bp", "mp"))):
        u1, u2 = rr[meth]["thr_target_calibrated"]
        p1, p2 = rule_pass(tt, k1, k2, u1, u2)
        tt[f"pass_{meth}_tc"] = p1 | p2
        p1, p2 = rule_pass(inj_all, k1, k2, u1, u2)
        rec = (p1 & loc_ok(inj_all, k1)) | (p2 & loc_ok(inj_all, k2))
        recs_tc.append(recovery_table(inj_all, rec, f"{meth}_tc"))
        pn1, pn2 = rule_pass(null_all, k1, k2, u1, u2)
        rr[meth]["control_far_at_tc"] = float((pn1 | pn2).mean())
    Rtc = pd.concat(recs_tc, ignore_index=True)
    Rtc.to_csv(lo / "recovery_target_calibrated.csv", index=False)
    rep["targets_tc"] = {f"n_pass_{m}_tc": int(tt[f"pass_{m}_tc"].sum()) for m in ("paper", "plate")}
    rep["targets_tc"]["n_both_tc"] = int((tt.pass_paper_tc & tt.pass_plate_tc).sum())
    rep["targets_tc"]["n_plate_only_tc"] = int((tt.pass_plate_tc & ~tt.pass_paper_tc).sum())
    rep["targets_tc"]["n_paper_only_tc"] = int((~tt.pass_plate_tc & tt.pass_paper_tc).sum())
    rep["recovery_all_tc"] = {m: {f"{k[0]}_{k[1]}": v for k, v in g.set_index(["shape", "depth"])["all"].round(3)
                                  .to_dict().items()} for m, g in Rtc.groupby("method")}
    bins = pd.cut(tt.depth_gaia, [0, 0.2, 0.4, 0.75, 1.5, 10])
    rep["targets_pass_by_gaia_depth"] = {m: tt.groupby(bins, observed=True)[f"pass_{m}"].mean().round(3).astype(float)
                                         .rename(index=str).to_dict() for m in ("paper", "plate", "gbm", "cnn")}
    cols = ["id", "P0", "dur", "depth_gaia", "n_rows", "n_det", "pass_v1", "pass_paper", "pass_plate", "pass_gbm",
            "pass_cnn", "pass_paper_tc", "pass_plate_tc", "z_b", "z_m", "z_bp", "z_mp", "s_gbm", "s_cnn", "d_b", "d_m",
            "d_bp", "d_mp", "d_loc", "ns_loc", "ns_b", "ns_m", "ns_bp", "ns_mp"]
    tt[cols].to_csv(lo / "targets.csv", index=False)
    tn[["id", "rep", "z_b", "z_m", "z_bp", "z_mp", "s_gbm", "s_cnn"] + [f"pass_{m}" for m in
                                                                       ("paper", "plate", "gbm", "cnn")]].to_csv(
        lo / "target_nulls.csv", index=False)
    rep["thresholds"] = thr
    (lo / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    np.savez(lo / "cnn_norm.npz", mu=mu, sd=sd)


if __name__ == "__main__":
    main()
