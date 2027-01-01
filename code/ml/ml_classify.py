import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_common as mc

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

CLASSES = ["A1", "A2", "B", "D"]
DT_EDGES = np.logspace(np.log10(0.5), np.log10(40000), 25)
DM_EDGES = np.linspace(-2.5, 2.5, 25)
LS_FMIN, LS_FMAX = 1 / 3000.0, 1 / 2.0


def star_features(g, ref):
    from astropy.timeseries import LombScargle
    t = g.jd.values
    yr = 1900 + (t - mc.JD_1900) / 365.25
    det = g.det.values
    cov = g.lim.values >= ref + mc.COVER
    faint = cov & (~det | (g.mag.values > ref + mc.FADE))
    p = np.clip(g.p_faint.values, 1e-4, 0.9999)
    f = {"ref": ref, "n_det": int(det.sum()), "n_cov": int(cov.sum())}
    r = g.mag.values[det] - ref
    td = t[det]
    sig = np.maximum((g.q84.values[det] - g.q16.values[det]) / 2, 0.02)
    u = (r - g.q50.values[det]) / sig
    q = np.percentile(r, [1, 5, 16, 50, 84, 95, 99])
    f.update({"r_std": r.std(), "r_mad": 1.4826 * np.median(np.abs(r - q[3])), "r_iqr": q[4] - q[2],
              "r_p95_p5": q[5] - q[1], "r_p99_p1": q[6] - q[0], "r_skew": pd.Series(r).skew(),
              "r_kurt": pd.Series(r).kurt(), "r_frac_faint05": np.mean(r > 0.5), "r_frac_bright05": np.mean(r < -0.5)})
    f.update({"u_mad": 1.4826 * np.median(np.abs(u - np.median(u))), "u_std": np.std(np.clip(u, -20, 20)),
              "u_frac3": np.mean(np.abs(u) > 3), "u_skew": pd.Series(np.clip(u, -20, 20)).skew(),
              "u_frac_faint3": np.mean(u > 3), "u_frac_bright3": np.mean(u < -3)})
    F, Pq = faint[cov].sum(), p[cov].sum()
    f["faint_obs"] = F / max(cov.sum(), 1)
    f["faint_exp"] = Pq / max(cov.sum(), 1)
    f["faint_z"] = (F - Pq) / np.sqrt(max((p[cov] * (1 - p[cov])).sum(), 1e-3))
    uc = np.clip(u, -10, 10)
    f["eta_u"] = np.mean(np.diff(uc) ** 2) / max(np.var(uc), 1e-6) if len(uc) > 2 else np.nan
    for lab, lo, hi in (("c_1d", 0, 1.5), ("c_30d", 5, 30), ("c_300d", 60, 300), ("c_3000d", 1000, 3000)):
        f[lab] = lag_corr(td, uc, lo, hi)
    try:
        ls = LombScargle(td, r)
        fr, pw = ls.autopower(minimum_frequency=LS_FMIN, maximum_frequency=LS_FMAX, samples_per_peak=5)
        i = int(np.argmax(pw))
        f["ls_logP"], f["ls_power"] = np.log10(1 / fr[i]), pw[i]
        lp = (fr > 1 / 1500) & (fr < 1 / 80)
        sp = fr > 1 / 80
        f["ls_power_lpv"] = pw[lp].max() if lp.any() else np.nan
        f["ls_logP_lpv"] = np.log10(1 / fr[lp][np.argmax(pw[lp])]) if lp.any() else np.nan
        f["ls_power_short"] = pw[sp].max() if sp.any() else np.nan
        f["ls_amp_lpv"] = 2 * np.sqrt(2 * f["ls_power_lpv"]) * np.std(r) if lp.any() else np.nan
    except Exception:
        pass
    yb = np.floor(yr[cov])
    s_all = (F + 1) / (Pq + 1)
    d = pd.DataFrame({"y": yb, "f": faint[cov], "q": np.clip(s_all * p[cov], 1e-4, 0.999)})
    d["v"] = d.q * (1 - d.q)
    gy = d.groupby("y").agg(f=("f", "sum"), q=("q", "sum"), v=("v", "sum"), n=("f", "size"))
    gy = gy[gy.n >= 5]
    f["fade_zmax"] = float(((gy.f - gy.q) / np.sqrt(gy.v.clip(lower=0.5))).max()) if len(gy) else np.nan
    b5 = pd.DataFrame({"b": np.floor(yr[det] / 5) * 5, "r": r}).groupby("b").r.agg(["median", "size"])
    b5 = b5[b5["size"] >= 5]
    f["trend"] = float(np.polyfit(b5.index.values, b5["median"].values, 1)[0] * 100) if len(b5) >= 4 else np.nan
    f["dec_med_spread"] = float(b5["median"].max() - b5["median"].min()) if len(b5) >= 2 else np.nan
    f["span_yr"] = yr[det].max() - yr[det].min()
    img = np.zeros((2, len(DT_EDGES) - 1, len(DM_EDGES) - 1), np.float32)
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(td))
    if len(idx) > 600:
        idx = np.sort(rng.choice(idx, 600, replace=False))
    tt, mm = td[idx], g.mag.values[det][idx]
    i, j = np.triu_indices(len(tt), 1)
    img[0] = np.histogram2d(np.abs(tt[j] - tt[i]), (mm[j] - mm[i]) * np.sign(tt[j] - tt[i]),
                            [DT_EDGES, DM_EDGES])[0]
    nd = cov & ~det
    if nd.any():
        tn, ln = t[nd], g.lim.values[nd]
        if len(tn) > 300:
            k = np.sort(rng.choice(len(tn), 300, replace=False))
            tn, ln = tn[k], ln[k]
        DT = tn[:, None] - tt[None, :]
        DM = ln[:, None] - mm[None, :]
        img[1] = np.histogram2d(np.abs(DT).ravel(), (DM * np.sign(DT)).ravel(), [DT_EDGES, DM_EDGES])[0]
    img /= max(img.sum(), 1.0)
    return f, img


def lag_corr(t, u, lo, hi, nmax=20000):
    dt = t[None, :] - t[:, None]
    i, j = np.where((dt > lo) & (dt <= hi))
    if len(i) < 20:
        return np.nan
    if len(i) > nmax:
        k = np.random.default_rng(SEED + 1).choice(len(i), nmax, replace=False)
        i, j = i[k], j[k]
    return float(np.corrcoef(u[i], u[j])[0, 1])


def feat_job(args):
    sid, g, ref = args
    try:
        f, img = star_features(g, ref)
    except Exception as ex:
        return sid, {"error": str(ex)[:80]}, None
    return sid, f, img


def run_features(a, od):
    files = sorted((mc.ML / f"rows_{a.rows_tag}").glob("rows_[0-9]*.parquet"))
    for k in ([a.k] if a.k >= 0 else range(len(files))):
        a.k = k
        features_chunk(a, od, files)


def features_chunk(a, od, files):
    from ml_eb import load_rows
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    use = stars[stars.usable & (stars.err == "")]
    fp = files[a.k]
    sids = pd.read_parquet(fp, columns=["sid"]).sid.unique()
    uset = set(use.sid)
    sids = [s for s in sids if s in uset]
    fo = od / f"feat_{a.k:03d}.parquet"
    if fo.exists():
        print(f"{fo} exists, skipped")
        return
    if not sids:
        return
    rows = load_rows(sids, a.rows_tag, a.plate_tag)
    ref = dict(zip(stars.sid, stars.ref))
    jobs = [(s, rows[s], ref[s]) for s in sids if s in rows]
    recs, imgs, ids = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for sid, f, img in ex.map(feat_job, jobs, chunksize=8):
            recs.append({"sid": sid, **f})
            if img is not None:
                imgs.append(img)
                ids.append(sid)
    pd.DataFrame(recs).to_parquet(fo, index=False)
    np.savez_compressed(od / f"dmdt_{a.k:03d}.npz", sid=np.array(ids), img=np.stack(imgs))
    print(f"chunk {a.k}: {len(recs)} stars -> {fo}", flush=True)


def load_all(od, rows_tag):
    stars = pd.read_parquet(mc.ML / f"rows_{rows_tag}" / "stars.parquet")
    F = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("feat_*.parquet"))], ignore_index=True)
    F = F[F.get("error", pd.Series("", index=F.index)).fillna("") == ""].drop(columns=["error"], errors="ignore")
    F = F.merge(stars[["sid", "id", "tier", "ra", "dec", "train", "G", "bp_rp", "period", "ecl_depth", "amp_g_main",
                       "depth_g"]], on="sid")
    F = F[(F.tier != "D") | ~F.train]
    imgs, ids = [], []
    for f in sorted(od.glob("dmdt_*.npz")):
        z = np.load(f)
        imgs.append(z["img"]), ids.append(z["sid"])
    pos = pd.Series(np.arange(sum(len(i) for i in ids)), index=np.concatenate(ids))
    F = F[F.sid.isin(pos.index)].reset_index(drop=True)
    img = np.concatenate(imgs)[pos.reindex(F.sid).values]
    return F, img


FEATS = None


def feat_cols(F):
    drop = {"sid", "id", "tier", "ra", "dec", "train", "G", "bp_rp", "period", "ecl_depth", "amp_g_main", "depth_g",
            "fold", "y"}
    return [c for c in F.columns if c not in drop]


def sky_folds(F, k=5, seed=SEED + 2):
    cell = (np.floor(F.ra / 10).astype(int) * 100 + np.floor((F.dec + 90) / 10).astype(int))
    u = np.unique(cell)
    rng = np.random.default_rng(seed)
    fmap = dict(zip(u, rng.integers(0, k, len(u))))
    return cell.map(fmap).values


def cnn_cls(nx, ncls):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                   nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(3), nn.Flatten())
            self.x = nn.Sequential(nn.Linear(nx, 64), nn.ReLU())
            self.h = nn.Sequential(nn.Linear(32 * 9 + 64, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, ncls))

        def forward(self, im, x):
            import torch
            return self.h(torch.cat([self.c(im), self.x(x)], 1))
    return Net()


def fit_cnn(im_tr, x_tr, y_tr, im_va, x_va, y_va, ncls, seed=SEED):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    net = cnn_cls(x_tr.shape[1], ncls)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    w = torch.tensor(len(y_tr) / (ncls * np.bincount(y_tr, minlength=ncls)), dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    itr, xtr, ytr = T(im_tr), T(x_tr), T(y_tr, torch.long)
    iva, xva, yva = T(im_va), T(x_va), T(y_va, torch.long)
    best, bad, state = np.inf, 0, None
    for ep in range(60):
        net.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(net(itr[b], xtr[b]), ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(net(iva, xva), yva))
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state)
    return net


def run_train(a, od):
    import lightgbm as lgb
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.preprocessing import QuantileTransformer
    lo = od / f"train_{a.ltag}"
    if lo.exists():
        sys.exit(f"{lo} exists")
    lo.mkdir()
    F, img = load_all(od, a.rows_tag)
    cols = feat_cols(F)
    F["y"] = F.tier.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    F["fold"] = sky_folds(F)
    y = F.y.values
    X = F[cols].astype(float)
    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED)
    im = np.log1p(img * 1e4).astype(np.float32)
    oof = {m: np.zeros((len(F), len(CLASSES))) for m in ("gbm", "cnn", "base")}
    params = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=0.03, num_leaves=31,
                  min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED,
                  verbose=-1, num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    imp = pd.Series(0.0, index=cols)
    for k in range(5):
        te = F.fold.values == k
        trn = ~te
        rng = np.random.default_rng(SEED + 10 + k)
        va = trn & (rng.random(len(F)) < 0.15)
        tr = trn & ~va
        cw = len(y[tr]) / (len(CLASSES) * np.bincount(y[tr], minlength=len(CLASSES)))
        d1 = lgb.Dataset(X[tr], y[tr], weight=cw[y[tr]])
        d2 = lgb.Dataset(X[va], y[va], weight=cw[y[va]], reference=d1)
        b = lgb.train(params, d1, 4000, valid_sets=[d2], callbacks=[lgb.early_stopping(150, verbose=False)])
        oof["gbm"][te] = b.predict(X[te], num_iteration=b.best_iteration)
        imp += pd.Series(b.feature_importance("gain"), index=cols)
        Xq = qt.fit(X[tr].fillna(X[tr].median())).transform(X.fillna(X[tr].median())).astype(np.float32)
        net = fit_cnn(im[tr], Xq[tr], y[tr], im[va], Xq[va], y[va], len(CLASSES), seed=SEED + k)
        net.eval()
        with torch.no_grad():
            oof["cnn"][te] = torch.softmax(net(torch.tensor(im[te]), torch.tensor(Xq[te])), 1).numpy()
        bc = ["r_mad", "faint_z", "ls_power_lpv"]
        lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xq[tr][:, [cols.index(c) for c in bc]], y[tr])
        oof["base"][te] = lr.predict_proba(Xq[te][:, [cols.index(c) for c in bc]])
        print(f"fold {k}: {te.sum()} test stars", flush=True)
    rep = {"n": int(len(F)), "by_class": F.tier.value_counts().to_dict(), "features": cols}
    for m, P in oof.items():
        pred = P.argmax(1)
        cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
        rep[m] = {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float((pred == y).mean()),
                  "recall": dict(zip(CLASSES, (cm.diagonal() / cm.sum(1)).round(3).tolist())),
                  "precision": dict(zip(CLASSES, (cm.diagonal() / np.maximum(cm.sum(0), 1)).round(3).tolist())),
                  "confusion": cm.tolist()}
    ens = (oof["gbm"] + oof["cnn"]) / 2
    pred = ens.argmax(1)
    rep["ensemble"] = {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float((pred == y).mean())}
    rep["gbm_importance_top"] = (imp / imp.sum()).sort_values(ascending=False).round(4).head(20).to_dict()
    out = F[["sid", "id", "tier", "ra", "dec", "fold"]].copy()
    for m, P in list(oof.items()) + [("ens", ens)]:
        for i, c in enumerate(CLASSES):
            out[f"p_{m}_{c}"] = P[:, i]
    out.to_parquet(lo / "oof.parquet", index=False)
    (lo / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k != "features"}, indent=1, default=float))


def run_embed(a, od):
    import umap
    from sklearn.preprocessing import QuantileTransformer
    F, _ = load_all(od, a.rows_tag)
    cols = feat_cols(F)
    X = F[cols].astype(float)
    Xq = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED).fit_transform(
        X.fillna(X.median()))
    emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=SEED, n_jobs=1).fit_transform(Xq)
    out = F[["sid", "id", "tier"]].copy()
    out["u1"], out["u2"] = emb[:, 0], emb[:, 1]
    fo = od / f"embed_{a.ltag}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    out.to_parquet(fo, index=False)
    print(out.groupby("tier")[["u1", "u2"]].median())


def run_anomaly(a, od):
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import QuantileTransformer
    lo = od / f"train_{a.ltag}"
    F, _ = load_all(od, a.rows_tag)
    cols = feat_cols(F)
    oof = pd.read_parquet(lo / "oof.parquet")
    F = F.merge(oof.drop(columns=["id", "tier", "ra", "dec"]), on="sid")
    F["p_var"] = 1 - F.p_ens_D
    X = F[cols].astype(float)
    Xq = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED).fit_transform(
        X.fillna(X.median()))
    F["iso"] = np.nan
    for c in CLASSES:
        m = (F.tier == c).values
        iso = IsolationForest(n_estimators=500, random_state=SEED).fit(Xq[m])
        F.loc[m, "iso"] = -iso.score_samples(Xq[m])
    keep = ["id", "tier", "ra", "dec", "G", "bp_rp", "period", "ref", "n_det", "p_ens_A1", "p_ens_A2", "p_ens_B",
            "p_ens_D", "p_var", "iso", "r_mad", "u_mad", "faint_obs", "faint_exp", "faint_z", "ls_logP", "ls_power",
            "ls_logP_lpv", "ls_power_lpv", "fade_zmax", "trend", "dec_med_spread"]
    F.loc[F.tier == "D"].sort_values("p_var", ascending=False)[keep].head(200).to_csv(lo / "controls_called_variable.csv", index=False)
    F.loc[F.tier != "D"].sort_values("p_ens_D", ascending=False)[keep].head(300).to_csv(lo / "variables_called_constant.csv", index=False)
    F.sort_values("iso", ascending=False).groupby("tier").head(50)[keep].to_csv(lo / "isolation_outliers.csv", index=False)
    s = {"controls_p_var_gt_0.9": int(((F.tier == "D") & (F.p_var > 0.9)).sum()),
         "controls_p_var_gt_0.5": int(((F.tier == "D") & (F.p_var > 0.5)).sum()),
         "variables_pD_gt_0.9": F[F.tier != "D"].groupby("tier").apply(lambda x: int((x.p_ens_D > 0.9).sum())).to_dict()}
    (lo / "anomaly_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["features", "train", "embed", "anomaly"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--ltag", default="v1")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v1")
    ap.add_argument("--k", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = ap.parse_args()
    od = mc.ML / f"cls_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    {"features": run_features, "train": run_train, "embed": run_embed, "anomaly": run_anomaly}[a.mode](a, od)


if __name__ == "__main__":
    main()
