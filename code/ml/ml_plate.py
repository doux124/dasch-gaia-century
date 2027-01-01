import argparse
import hashlib
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

import ml_common as mc

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

MBINS = [0.5, 1.0, 1.5, 2.0, 3.0, 99.0]
PRIOR = 20.0
STAR_FEATS = ["bp_rp", "g_minus_ref", "abs_b", "dec", "rej_blend_c", "rej_blend_bc", "rej_suspected_defect",
              "rej_bflags", "rej_local_bin_reject", "soft_14", "soft_20", "soft_23", "soft_26", "soft_28", "soft_30",
              "near_lim_frac", "med_err", "ref"]
ROW_FEATS = ["scode", "margin", "lim", "year", "season_s", "season_c", "exp", "r", "r_rel", "n_exp_plate"]
LOO_LEVELS = ("e", "p", "ns", "n")
LOO_FEATS = [f"{lv}_{x}" for lv in LOO_LEVELS for x in ("ncov", "ffrac", "dres")]
MISS_FEATS = ROW_FEATS + LOO_FEATS + STAR_FEATS
DET_FEATS = MISS_FEATS + ["cdist", "soft_b14", "soft_b20", "soft_b23", "soft_b26", "soft_b28", "soft_b30"]
NFOLD_OOF = 5
QUANTS = (0.16, 0.5, 0.84)


def rows_dir(tag):
    return mc.ML / f"rows_{tag}"


def load_stars(rtag):
    s = pd.read_parquet(rows_dir(rtag) / "stars.parquet")
    s["abs_b"] = np.abs(mc.gal_b(s.ra.values, s.dec.values))
    s["g_minus_ref"] = s.G - s.ref
    return s


def chunk_files(rtag):
    return sorted(rows_dir(rtag).glob("rows_[0-9]*.parquet"))


def series_codes(rtag):
    f = rows_dir(rtag) / "series_codes.json"
    if f.exists():
        return json.loads(f.read_text())
    names = set()
    for fp in chunk_files(rtag):
        names |= set(pd.read_parquet(fp, columns=["series"]).series.unique())
    codes = {s: i for i, s in enumerate(sorted(names))}
    f.write_text(json.dumps(codes))
    return codes


def add_keys(r, codes):
    r["scode"] = r.series.map(codes).astype(np.int32)
    r["pkey"] = r.scode.astype(np.int64) * 1_000_000 + r.plate.astype(np.int64)
    r["ekey"] = r.pkey * 100 + r.exp.astype(np.int64)
    r["night"] = np.floor(r.jd.values).astype(np.int64)
    r["nskey"] = r.night * 1000 + r.scode
    return r


def unitvec(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)


def solve_centres(key, v, d):
    uk, inv = np.unique(key, return_inverse=True)
    G = len(uk)
    A = np.zeros((G, 3, 3))
    b = np.zeros((G, 3))
    cd = np.cos(np.radians(d))
    for i in range(3):
        b[:, i] = np.bincount(inv, weights=cd * v[:, i], minlength=G)
        for j in range(i, 3):
            A[:, i, j] = A[:, j, i] = np.bincount(inv, weights=v[:, i] * v[:, j], minlength=G)
    n = np.bincount(inv, minlength=G)
    ok = n >= 5
    c = np.full((G, 3), np.nan)
    det = np.linalg.det(A[ok])
    good = np.abs(det) > 1e-12
    idx = np.where(ok)[0][good]
    c[idx] = np.linalg.solve(A[idx], b[idx][..., None])[..., 0]
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    pred = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", c[inv], v), -1, 1)))
    rms = np.sqrt(np.bincount(inv, weights=np.nan_to_num((pred - d) ** 2, nan=1e6), minlength=G) / np.maximum(n, 1))
    return uk, c, n, rms


def run_centres(a, od):
    codes = series_codes(a.rows_tag)
    stars = load_stars(a.rows_tag)
    sv = unitvec(stars.ra.values, stars.dec.values)
    parts = []
    for fp in chunk_files(a.rows_tag):
        r = pd.read_parquet(fp, columns=["sid", "series", "plate", "exp", "jd", "det", "cdist"])
        r = r[r.det & r.cdist.notna()]
        parts.append(add_keys(r, codes)[["sid", "pkey", "ekey", "cdist"]])
    r = pd.concat(parts, ignore_index=True)
    v = sv[r.sid.values]
    out = {}
    for lab, key in (("e", r.ekey.values), ("p", r.pkey.values)):
        uk, c, n, rms = solve_centres(key, v, r.cdist.values.astype(float))
        out[lab] = pd.DataFrame({"key": uk, "cx": c[:, 0], "cy": c[:, 1], "cz": c[:, 2], "n": n, "rms": rms})
        good = (n >= 5) & (rms < 0.05)
        print(f"{lab}: {len(uk):,} groups, {good.sum():,} good (n>=5, rms<0.05 deg); median rms of good "
              f"{np.median(rms[good]):.4f} deg", flush=True)
    for lab, df in out.items():
        df.to_parquet(od / f"centres_{lab}.parquet", index=False)
    sc = (r.pkey.values // 1_000_000).astype(int)
    rmax = pd.Series(r.cdist.values).groupby(sc).quantile(0.98)
    (od / "rmax.json").write_text(json.dumps({str(k): float(v) for k, v in rmax.items()}))


def row_radius(r, stars, ce, cp):
    sv = unitvec(stars.ra.values, stars.dec.values)[r.sid.values]
    good_e = ce[(ce.n >= 5) & (ce.rms < 0.05)].set_index("key")
    good_p = cp[(cp.n >= 5) & (cp.rms < 0.05)].set_index("key")
    c = good_e.reindex(r.ekey.values)[["cx", "cy", "cz"]].to_numpy(copy=True)
    cpp = good_p.reindex(r.pkey.values)[["cx", "cy", "cz"]].to_numpy()
    miss = np.isnan(c[:, 0])
    c[miss] = cpp[miss]
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", c, sv), -1, 1)))


def covered_terms(r, ref):
    m = r.lim.values - ref
    cov = m >= mc.COVER
    faint = cov & (~r.det.values | (r.mag.values > ref + mc.FADE))
    res = np.where(r.det.values & cov, np.clip(r.mag.values - ref, -1.0, 1.5), 0.0)
    detc = r.det.values & cov
    return cov, faint, detc, res


def run_expo(a, od):
    codes = series_codes(a.rows_tag)
    stars = load_stars(a.rows_tag)
    ctrl = set(stars.sid[stars.tier == "D"])
    parts = []
    for fp in chunk_files(a.rows_tag):
        r = pd.read_parquet(fp, columns=["sid", "series", "plate", "exp", "jd", "det", "mag", "lim"])
        r = r[r.sid.isin(ctrl)]
        if not len(r):
            continue
        r = add_keys(r, codes)
        ref = stars.ref.values[r.sid.values]
        cov, faint, detc, res = covered_terms(r, ref)
        parts.append(pd.DataFrame({"ekey": r.ekey, "pkey": r.pkey, "nskey": r.nskey, "night": r.night,
                                   "cov": cov.astype(np.int32), "faint": faint.astype(np.int32),
                                   "detc": detc.astype(np.int32), "res": res, "res2": res ** 2}))
    c = pd.concat(parts, ignore_index=True)
    for lv, key in (("e", "ekey"), ("p", "pkey"), ("ns", "nskey"), ("n", "night")):
        g = c.groupby(key)[["cov", "faint", "detc", "res", "res2"]].sum()
        g.index.name = "key"
        g.reset_index().to_parquet(od / f"expo_{lv}.parquet", index=False)
        print(f"{lv}: {len(g):,} keys, median covered controls {g['cov'].median():.0f}", flush=True)
    ne = []
    for fp in chunk_files(a.rows_tag):
        r = add_keys(pd.read_parquet(fp, columns=["series", "plate", "exp", "jd"]), codes)
        ne.append(r.groupby("pkey").exp.max())
    pd.concat(ne).groupby(level=0).max().rename("n_exp").reset_index().rename(
        columns={"pkey": "key"}).to_parquet(od / "expo_nexp.parquet", index=False)
    pglob = float(c.faint.sum() / c["cov"].sum())
    (od / "expo_meta.json").write_text(json.dumps({"p_global": pglob}))
    print(f"global covered faint rate {pglob:.4f}")


class Feats:
    def __init__(self, a, od):
        self.codes = series_codes(a.rows_tag)
        self.stars = load_stars(a.rows_tag).set_index("sid", drop=False).sort_index()
        self.ctrl = np.zeros(int(self.stars.sid.max()) + 1, bool)
        self.ctrl[self.stars.sid[self.stars.tier == "D"].values] = True
        self.ce = pd.read_parquet(od / "centres_e.parquet")
        self.cp = pd.read_parquet(od / "centres_p.parquet")
        self.expo = {lv: pd.read_parquet(od / f"expo_{lv}.parquet").set_index("key") for lv in LOO_LEVELS}
        self.nexp = pd.read_parquet(od / "expo_nexp.parquet").set_index("key").n_exp
        self.pg = json.loads((od / "expo_meta.json").read_text())["p_global"]
        self.rmax = pd.Series(json.loads((od / "rmax.json").read_text())).rename(index=int)

    def build(self, r):
        r = add_keys(r, self.codes)
        st = self.stars.loc[r.sid.values]
        ref = st.ref.values
        f = pd.DataFrame(index=r.index)
        f["scode"] = r.scode.values
        f["margin"] = r.lim.values - ref
        f["lim"] = r.lim.values
        yr = 1900.0 + (r.jd.values - mc.JD_1900) / 365.25
        f["year"] = yr
        f["season_s"], f["season_c"] = np.sin(2 * np.pi * yr), np.cos(2 * np.pi * yr)
        f["exp"] = r.exp.values
        f["r"] = row_radius(r, self.stars, self.ce, self.cp)
        f["r_rel"] = f["r"].values / self.rmax.reindex(r.scode.values).values
        f["n_exp_plate"] = self.nexp.reindex(r.pkey.values).values
        own_cov, own_faint, own_detc, own_res = covered_terms(r, ref)
        isc = self.ctrl[r.sid.values]
        own = pd.DataFrame({"sid": r.sid.values, "cov": (isc & own_cov).astype(np.int64),
                            "faint": (isc & own_faint).astype(np.int64), "detc": (isc & own_detc).astype(np.int64),
                            "res": np.where(isc, own_res, 0.0)})
        for lv, key in (("e", "ekey"), ("p", "pkey"), ("ns", "nskey"), ("n", "night")):
            e = self.expo[lv].reindex(r[key].values)
            own["k"] = r[key].values
            o = own.groupby(["sid", "k"])[["cov", "faint", "detc", "res"]].transform("sum")
            ncov = e["cov"].fillna(0).values - o["cov"].values
            nf = e["faint"].fillna(0).values - o["faint"].values
            nd = e["detc"].fillna(0).values - o["detc"].values
            sr = e["res"].fillna(0).values - o["res"].values
            f[f"{lv}_ncov"] = ncov
            f[f"{lv}_ffrac"] = (nf + 2 * self.pg) / (ncov + 2)
            f[f"{lv}_dres"] = np.where(nd > 0, sr / np.maximum(nd, 1), np.nan)
        for c in STAR_FEATS:
            f[c] = st[c].values
        f["err"] = r.err.values
        f["near_lim"] = r.near_lim.values.astype(np.int8)
        f["cdist"] = r.cdist.values
        for b in (14, 20, 23, 26, 28, 30):
            f[f"soft_b{b}"] = ((r.soft.values >> b) & 1).astype(np.int8)
        f = f.astype({c: np.float32 for c in f.columns if c != "scode"})
        cov = f["margin"].values >= mc.COVER
        faint = cov & (~r.det.values | (r.mag.values > ref + mc.FADE))
        return f, cov, faint, ref


def table_rates(tr, te):
    for d in (tr, te):
        d["mbin"] = np.digitize(d.margin.values, MBINS[1:-1])
        d["y2"] = (np.floor(d.year.values / 2) * 2).astype(int)
    pm = tr.groupby("mbin").y.mean()
    g2 = tr.groupby(["scode", "mbin"]).y.agg(["sum", "size"]).reset_index()
    g2["p2"] = (g2["sum"] + PRIOR * pm.reindex(g2.mbin).values) / (g2["size"] + PRIOR)
    g3 = tr.groupby(["scode", "y2", "mbin"]).y.agg(["sum", "size"]).reset_index().merge(
        g2[["scode", "mbin", "p2"]], on=["scode", "mbin"])
    g3["p3"] = (g3["sum"] + PRIOR * g3.p2) / (g3["size"] + PRIOR)
    out = te[["scode", "mbin", "y2"]].merge(g2[["scode", "mbin", "p2"]], on=["scode", "mbin"], how="left").merge(
        g3[["scode", "y2", "mbin", "p3"]], on=["scode", "y2", "mbin"], how="left")
    p2 = out.p2.fillna(pm.reindex(te.mbin.values).reset_index(drop=True)).values
    p3 = out.p3.fillna(pd.Series(p2)).values
    return p2, p3


def metrics(y, p):
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan, "mean_p": float(p.mean()),
            "mean_y": float(y.mean())}


def run_train(a, od):
    F = Feats(a, od)
    st = F.stars
    ctrl_sids = st.sid[(st.tier == "D") & (st.err == "")]
    tr_sid = set(ctrl_sids[st.loc[ctrl_sids].train])
    te_sid = set(ctrl_sids[~st.loc[ctrl_sids].train])
    rng = np.random.default_rng(SEED)
    va_sid = set(rng.choice(sorted(tr_sid), int(0.2 * len(tr_sid)), replace=False))
    M, D = [], []
    for fp in chunk_files(a.rows_tag):
        r = pd.read_parquet(fp)
        r = r[r.sid.isin(tr_sid | te_sid)].reset_index(drop=True)
        if not len(r):
            continue
        f, cov, faint, ref = F.build(r)
        f["sid"] = r.sid.values
        f["y"] = faint.astype(np.int8)
        M.append(f[cov])
        dm = r.det.values
        g = f[dm].copy()
        g["res"] = np.clip(r.mag.values[dm] - ref[dm], -1.0, 1.5)
        D.append(g)
    M = pd.concat(M, ignore_index=True)
    D = pd.concat(D, ignore_index=True)
    split = lambda d: (d[d.sid.isin(tr_sid - va_sid)], d[d.sid.isin(va_sid)], d[d.sid.isin(te_sid)])
    mtr, mva, mte = split(M)
    cap = lambda d, n: d.sample(n, random_state=SEED + 1) if len(d) > n else d
    mtr, mva = cap(mtr, a.max_train), cap(mva, a.max_train // 4)
    print(f"miss model rows: train {len(mtr):,} val {len(mva):,} test {len(mte):,}; faint rate {M.y.mean():.4f}",
          flush=True)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED,
                  num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), verbose=-1)
    dtr = lgb.Dataset(mtr[MISS_FEATS], mtr.y, categorical_feature=["scode"], free_raw_data=False)
    dva = lgb.Dataset(mva[MISS_FEATS], mva.y, reference=dtr, categorical_feature=["scode"])
    bst = lgb.train(params, dtr, a.miss_rounds, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(500)])
    bst.save_model(str(od / "model_miss.txt"))
    p_ml = bst.predict(mte[MISS_FEATS], num_iteration=bst.best_iteration)
    trb = pd.concat([mtr, mva])
    p2, p3 = table_rates(trb[["scode", "margin", "year", "y"]].copy(), mte[["scode", "margin", "year"]].copy())
    pg = float(trb.y.mean())
    rep = {"n_rows": {"train": len(mtr), "val": len(mva), "test": len(mte)}, "best_iter": bst.best_iteration,
           "round_cap": a.miss_rounds, "n_stars": {"train": len(tr_sid - va_sid), "val": len(va_sid),
                                                   "test": int(mte.sid.nunique())},
           "test": {"global": metrics(mte.y.values, np.full(len(mte), pg)), "v2_table": metrics(mte.y.values, p2),
                    "v3_table": metrics(mte.y.values, p3), "ml": metrics(mte.y.values, p_ml)}}
    pf = [c for c in MISS_FEATS if c not in STAR_FEATS] + ["ref"]
    d1 = lgb.Dataset(mtr[pf], mtr.y, categorical_feature=["scode"], free_raw_data=False)
    d2 = lgb.Dataset(mva[pf], mva.y, reference=d1, categorical_feature=["scode"])
    b2 = lgb.train(params, d1, 3000, valid_sets=[d2], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(500)])
    b2.save_model(str(od / "model_miss_plateonly.txt"))
    p_po = b2.predict(mte[pf], num_iteration=b2.best_iteration)
    rep["test"]["ml_plate_only"] = metrics(mte.y.values, p_po)
    half = (np.floor(mte.year.values * 1000) % 2).astype(bool)
    sid = mte.sid.values
    yv = mte.y.values
    rep["test_star_scaled"] = {}
    for lab, p in (("global", np.full(len(mte), pg)), ("v2_table", p2), ("v3_table", p3), ("ml", p_ml),
                   ("ml_plate_only", p_po)):
        ps = np.empty(len(p))
        for h in (True, False):
            fit, ev = half == h, half != h
            F_ = pd.Series(yv[fit]).groupby(sid[fit]).sum()
            P_ = pd.Series(p[fit]).groupby(sid[fit]).sum()
            s = ((F_ + 1) / (P_ + 1)).reindex(sid[ev]).fillna(1.0).values
            ps[ev] = np.clip(p[ev] * s, 1e-4, 0.999)
        m = metrics(yv, ps)
        from sklearn.metrics import roc_auc_score
        aucs = [roc_auc_score(g.y, g.p) for _, g in pd.DataFrame({"s": sid, "y": yv, "p": ps}).groupby("s")
                if 20 <= g.y.sum() <= len(g) - 20]
        m["median_within_star_auc"] = float(np.median(aucs)) if aucs else np.nan
        rep["test_star_scaled"][lab] = m
    rep["test_within_star"] = {}
    from sklearn.metrics import roc_auc_score
    elig = pd.DataFrame({"s": sid, "y": yv}).groupby("s").y.agg(["sum", "size"])
    elig = set(elig.index[(elig["sum"] >= 20) & (elig["size"] - elig["sum"] >= 20)])
    rng_b = np.random.default_rng(SEED + 2)
    for lab, p in (("global", np.full(len(mte), pg)), ("v2_table", p2), ("v3_table", p3), ("ml", p_ml),
                   ("ml_plate_only", p_po)):
        dd = pd.DataFrame({"s": sid, "y": yv, "p": p})
        dd = dd[dd.s.isin(elig)]
        au = np.array([roc_auc_score(g.y, g.p) for _, g in dd.groupby("s")])
        bt = [np.median(au[rng_b.integers(0, len(au), len(au))]) for _ in range(1000)]
        rep["test_within_star"][lab] = {"median_auc": float(np.median(au)), "n_stars": int(len(au)),
                                        "boot90": [float(np.quantile(bt, 0.05)), float(np.quantile(bt, 0.95))],
                                        "pooled_auc": float(roc_auc_score(yv, p)) if lab != "global" else 0.5}

    imp = pd.Series(bst.feature_importance("gain"), index=MISS_FEATS).sort_values(ascending=False)
    rep["miss_importance_gain_top"] = (imp / imp.sum()).round(4).head(25).to_dict()
    cal = pd.DataFrame({"p": p_ml, "y": mte.y.values, "p3": p3})
    cal["bin"] = pd.qcut(cal.p, 20, duplicates="drop")
    cal.groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")).to_csv(
        od / "eval_calibration.csv")
    pd.DataFrame({"sid": mte.sid.values, "y": mte.y.values, "p_ml": p_ml, "p_po": p_po, "p2": p2, "p3": p3,
                  "margin": mte.margin.values, "scode": mte.scode.values, "year": mte.year.values}).to_parquet(
        od / "eval_test_rows.parquet", index=False)

    dtr_, dva_, dte_ = split(D)
    dtr_, dva_ = cap(dtr_, a.max_train), cap(dva_, a.max_train // 4)
    print(f"mag model rows: train {len(dtr_):,} val {len(dva_):,} test {len(dte_):,}", flush=True)
    qp = {}
    for q in QUANTS:
        pr = dict(params, objective="quantile", alpha=q, num_leaves=63)
        d1 = lgb.Dataset(dtr_[DET_FEATS], dtr_.res, categorical_feature=["scode"], free_raw_data=False)
        d2 = lgb.Dataset(dva_[DET_FEATS], dva_.res, reference=d1, categorical_feature=["scode"])
        b = lgb.train(pr, d1, a.q_rounds, valid_sets=[d2],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(500)])
        b.save_model(str(od / f"model_q{int(q * 100):02d}.txt"))
        rep.setdefault("best_iter_q", {})[str(q)] = b.best_iteration
        qp[q] = b.predict(dte_[DET_FEATS], num_iteration=b.best_iteration)
    res = dte_.res.values
    sig = (qp[0.84] - qp[0.16]) / 2
    z_ml = (res - qp[0.5]) / np.maximum(sig, 0.01)
    g = pd.DataFrame({"sid": dte_.sid.values, "res": res})
    med = g.groupby("sid").res.transform("median").values
    mad = g.groupby("sid").res.transform(lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))).values
    z_mad = (res - med) / np.maximum(mad, 0.01)
    z_err = (res - med) / np.maximum(dte_.err.values, 0.01)
    rep["mag_test"] = {k: {"frac_abs_z_lt1": float(np.mean(np.abs(z) < 1)), "frac_abs_z_gt3": float(np.mean(np.abs(z) > 3)),
                           "frac_abs_z_gt5": float(np.mean(np.abs(z) > 5))}
                       for k, z in (("ml_quantiles", z_ml), ("star_mad", z_mad), ("dasch_err", z_err))}
    rep["mag_test"]["coverage_16_84"] = float(np.mean((res >= qp[0.16]) & (res <= qp[0.84])))
    rep["mag_test"]["spearman_sigma_absres"] = float(pd.Series(sig).corr(pd.Series(np.abs(res - qp[0.5])), method="spearman"))
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def oof_folds(st):
    ctrl = st.sid[(st.tier == "D") & (st.err == "")]
    tr = np.array(sorted(ctrl[st.loc[ctrl].train].values))
    perm = np.random.default_rng(SEED + 3).permutation(len(tr))
    return pd.Series(perm % NFOLD_OOF, index=tr)


def run_oof(a, od):
    k = a.k
    rep = json.loads((od / "report.json").read_text())
    F = Feats(a, od)
    fold = oof_folds(F.stars)
    fit_sid = set(fold.index[fold.values != k])
    M, D = [], []
    for fp in chunk_files(a.rows_tag):
        r = pd.read_parquet(fp)
        r = r[r.sid.isin(fit_sid)].reset_index(drop=True)
        if not len(r):
            continue
        f, cov, faint, ref = F.build(r)
        f["y"] = faint.astype(np.int8)
        M.append(f[cov])
        dm = r.det.values
        g = f[dm].copy()
        g["res"] = np.clip(r.mag.values[dm] - ref[dm], -1.0, 1.5)
        D.append(g)
    M = pd.concat(M, ignore_index=True)
    D = pd.concat(D, ignore_index=True)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED,
                  num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), verbose=-1)
    print(f"fold {k}: {len(fit_sid):,} stars, miss rows {len(M):,}, mag rows {len(D):,}", flush=True)
    b = lgb.train(params, lgb.Dataset(M[MISS_FEATS], M.y, categorical_feature=["scode"]), int(rep["best_iter"]))
    b.save_model(str(od / f"model_miss_f{k}.txt"))
    for q in QUANTS:
        pr = dict(params, objective="quantile", alpha=q, num_leaves=63)
        b = lgb.train(pr, lgb.Dataset(D[DET_FEATS], D.res, categorical_feature=["scode"]),
                      int(rep["best_iter_q"][str(q)]))
        b.save_model(str(od / f"model_q{int(q * 100):02d}_f{k}.txt"))
    print(f"fold {k} done", flush=True)


def run_predict(a, od):
    F = Feats(a, od)
    bm = lgb.Booster(model_file=str(od / "model_miss.txt"))
    bq = {q: lgb.Booster(model_file=str(od / f"model_q{int(q * 100):02d}.txt")) for q in QUANTS}
    fold = oof_folds(F.stars)
    have_oof = all((od / f"model_miss_f{k}.txt").exists() for k in range(NFOLD_OOF))
    if have_oof:
        bm_f = {k: lgb.Booster(model_file=str(od / f"model_miss_f{k}.txt")) for k in range(NFOLD_OOF)}
        bq_f = {k: {q: lgb.Booster(model_file=str(od / f"model_q{int(q * 100):02d}_f{k}.txt")) for q in QUANTS}
                for k in range(NFOLD_OOF)}
        print("TRAIN-half controls get out-of-fold predictions", flush=True)
    else:
        print("WARNING: no fold models; TRAIN-half controls get in-sample predictions", flush=True)
    files = chunk_files(a.rows_tag)
    ks = [a.k] if a.k >= 0 else range(len(files))
    for k in ks:
        fo = od / files[k].name.replace("rows_", "pred_")
        if fo.exists():
            print(f"{fo} exists, skipped")
            continue
        r = pd.read_parquet(files[k])
        f, cov, faint, ref = F.build(r)
        out = pd.DataFrame({"p_faint": bm.predict(f[MISS_FEATS]).astype(np.float32),
                            "r": f["r"].values.astype(np.float32)})
        dm = r.det.values
        for q, b in bq.items():
            v = np.full(len(r), np.nan, np.float32)
            v[dm] = b.predict(f.loc[dm, DET_FEATS])
            out[f"q{int(q * 100):02d}"] = v
        fk = fold.reindex(r.sid.values).values
        out["oof_fold"] = np.where(np.isnan(fk), -1, fk).astype(np.int8)
        if have_oof:
            for j in range(NFOLD_OOF):
                m = fk == j
                if not m.any():
                    continue
                out.loc[m, "p_faint"] = bm_f[j].predict(f.loc[m, MISS_FEATS]).astype(np.float32)
                md = m & dm
                for q in QUANTS:
                    out.loc[md, f"q{int(q * 100):02d}"] = bq_f[j][q].predict(f.loc[md, DET_FEATS]).astype(np.float32)
        out.to_parquet(fo, index=False)
        print(f"pred {k}: {len(out):,} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["centres", "expo", "train", "oof", "predict"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--k", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    ap.add_argument("--max-train", type=int, default=6_000_000)
    ap.add_argument("--miss-rounds", type=int, default=8000)
    ap.add_argument("--q-rounds", type=int, default=5000)
    a = ap.parse_args()
    od = mc.ML / f"plate_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    {"centres": run_centres, "expo": run_expo, "train": run_train, "oof": run_oof,
     "predict": run_predict}[a.mode](a, od)


if __name__ == "__main__":
    main()
