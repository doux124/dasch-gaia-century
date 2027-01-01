import argparse
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dasch_clean import clean, read_raw

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
MIN_GOOD = 20
COVER_MARGIN, FADE = 0.5, 0.75
SEP_BINS = [2, 5, 10, 20, 40, 80, 180, 600]
ZP_RADII = [15, 30, 60, 120, 240]
ZP_MIN_N = 3


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def chord(arcmin):
    return 2 * np.sin(np.radians(arcmin / 60.0) / 2)


def rsig(x):
    x = np.asarray(x, dtype=float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) > 2 else np.nan


def load_one(args):
    sid, sid_name = args
    d = read_raw(DATA / "lc" / f"{sid_name}.csv.gz")
    c0 = clean(d, 99.0)
    good = c0[c0.use & c0.det & ~c0.near_lim]
    if len(good) < MIN_GOOD:
        return None
    ref = float(good.mag.median())
    c = clean(d, ref)
    out = pd.DataFrame({
        "sid": np.int32(sid),
        "ekey": c.series.astype(str) + c.plate.astype(int).astype(str).str.zfill(5) + "_" + c.exp.fillna(0).astype(int).astype(str),
        "series": c.series.astype(str), "jd": c.jd.values, "year": c.year.astype("float32").values,
        "det": c.det.values, "use": c.use.values, "near_lim": c.near_lim.values, "strict": c.strict.values,
        "mag": c.mag.astype("float32").values, "err": c.err.astype("float32").values,
        "lim": c.lim.astype("float32").values})
    out["resid"] = (out["mag"] - ref).astype("float32")
    out["covered"] = out["use"] & (out["lim"] >= ref + COVER_MARGIN)
    out["good"] = out["use"] & out["det"] & ~out["near_lim"]
    out["missed"] = out["covered"] & ~out["det"]
    out["faint"] = out["use"] & out["det"] & (out["resid"] > FADE)
    return ref, out


def build(tag_dir, workers):
    lst = pd.read_csv(DATA / "targets" / "tier_d_2026-12-04.csv")
    sm = pd.read_parquet(DATA / "clean" / "summary_v1_tierD_2026-12-05.parquet")
    keep = set(sm.loc[sm.n_det_good >= MIN_GOOD, "id"])
    lst = lst[lst["id"].isin(keep)].reset_index(drop=True)
    jobs = list(enumerate(lst["id"]))
    refs, parts = {}, []
    with ProcessPoolExecutor(workers) as ex:
        for (sid, _), res in zip(jobs, ex.map(load_one, jobs, chunksize=40)):
            if res is not None:
                refs[sid] = res[0]
                parts.append(res[1])
    rows = pd.concat(parts, ignore_index=True)
    rows["ekey"] = rows["ekey"].astype("category")
    rows["series"] = rows["series"].astype("category")
    stars = lst.loc[sorted(refs), ["id", "ra", "dec", "mag"]].rename(columns={"mag": "gaia_bp"})
    stars.insert(0, "sid", np.array(sorted(refs), dtype=np.int32))
    stars["ref"] = [refs[s] for s in stars.sid]
    stars.to_parquet(tag_dir / "stars.parquet", index=False)
    rows.to_parquet(tag_dir / "rows.parquet", index=False)
    return stars, rows


def exposure_table(rows):
    r = rows[rows.use]
    g = r.groupby("ekey", observed=True)
    ex = pd.DataFrame({
        "series": g["series"].first(), "year": g["year"].median(),
        "n_cov": g["covered"].sum(), "n_missed": g["missed"].sum(),
        "n_good": g["good"].sum(), "n_faint": g["faint"].sum()})
    gd = r[r.good].groupby("ekey", observed=True)["resid"]
    ex["med_resid"] = gd.median()
    ex["sig_resid"] = gd.agg(rsig)
    ex["miss_frac"] = ex.n_missed / ex.n_cov.where(ex.n_cov > 0)
    ex["faint_frac"] = ex.n_faint / ex.n_good.where(ex.n_good > 0)
    ex["bad"] = (ex.n_cov >= 5) & (((ex.n_missed + ex.n_faint) / ex.n_cov) > 1 / 3)
    return ex.reset_index()


def per_star_arrays(rows, nstar):
    g = rows.loc[rows.good, ["sid", "ekey", "resid"]].copy()
    g["e"] = g["ekey"].cat.codes.astype(np.int64)
    g = g.sort_values(["sid", "e"])
    starts = np.searchsorted(g["sid"].values, np.arange(nstar + 1))
    return g["e"].values, g["resid"].values.astype(float), starts


def pair_corr(stars, rows):
    nstar = int(stars.sid.max()) + 1
    e, r, st = per_star_arrays(rows, nstar)
    pos = np.full((nstar, 3), np.nan)
    pos[stars.sid.values] = unit(stars.ra.values, stars.dec.values)
    tree = cKDTree(np.nan_to_num(pos, nan=9.0))
    pairs = tree.query_pairs(chord(SEP_BINS[-1]), output_type="ndarray")
    out = []
    rng = np.random.default_rng(SEED)
    for i, j in pairs:
        sep = np.degrees(2 * np.arcsin(np.linalg.norm(pos[i] - pos[j]) / 2)) * 60
        if sep < SEP_BINS[0]:
            continue
        if sep > 180 and rng.random() > 0.1:
            continue
        ei, ri = e[st[i]:st[i + 1]], r[st[i]:st[i + 1]]
        ej, rj = e[st[j]:st[j + 1]], r[st[j]:st[j + 1]]
        _, a, b = np.intersect1d(ei, ej, assume_unique=True, return_indices=True)
        if len(a) < 20:
            continue
        x, y = ri[a], rj[b]
        ok = (np.abs(x) < 1) & (np.abs(y) < 1)
        x, y = x[ok], y[ok]
        if len(x) < 20:
            continue
        out.append((i, j, sep, len(x), float(np.corrcoef(x, y)[0, 1]), float(np.cov(x, y)[0, 1])))
    pc = pd.DataFrame(out, columns=["s1", "s2", "sep", "n_shared", "corr", "cov"])
    pc["bin"] = pd.cut(pc.sep, SEP_BINS)
    summ = pc.groupby("bin", observed=True).agg(
        n_pairs=("corr", "size"), median_shared=("n_shared", "median"), median_corr=("corr", "median"),
        mean_corr=("corr", "mean"), median_cov=("cov", "median")).reset_index()
    summ["bin"] = summ["bin"].astype(str)
    return summ


def loo(stars, rows, radius):
    nstar = int(stars.sid.max()) + 1
    e, r, st = per_star_arrays(rows, nstar)
    pos = np.full((nstar, 3), np.nan)
    pos[stars.sid.values] = unit(stars.ra.values, stars.dec.values)
    tree = cKDTree(np.nan_to_num(pos, nan=9.0))
    res = []
    for s in stars.sid.values:
        es, rs = e[st[s]:st[s + 1]], r[st[s]:st[s + 1]]
        nb = [k for k in tree.query_ball_point(pos[s], chord(radius)) if k != s]
        if not nb:
            res.append((s, len(es), 0, rsig(rs), np.nan, np.nan, np.nan))
            continue
        ne = np.concatenate([e[st[k]:st[k + 1]] for k in nb])
        nr = np.concatenate([r[st[k]:st[k + 1]] for k in nb])
        m = np.isin(ne, es)
        ne, nr = ne[m], nr[m]
        if len(ne) == 0:
            res.append((s, len(es), 0, rsig(rs), np.nan, np.nan, np.nan))
            continue
        df = pd.DataFrame({"e": ne, "r": nr}).groupby("e")["r"].agg(["median", "size"])
        df = df[df["size"] >= ZP_MIN_N]
        zp = pd.Series(df["median"]).reindex(es).to_numpy()
        has = np.isfinite(zp)
        if has.sum() < 10:
            res.append((s, len(es), int(has.sum()), rsig(rs), np.nan, np.nan, np.nan))
            continue
        before, after = rs[has], rs[has] - zp[has]
        res.append((s, len(es), int(has.sum()), rsig(rs), rsig(before), rsig(after),
                    float(np.mean(before > FADE)) - float(np.mean(after > FADE))))
    return pd.DataFrame(res, columns=["sid", "n_good", "n_zp", "sig_all", "sig_before", "sig_after",
                                      "faint_rate_drop"]).assign(radius=radius)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    tag_dir = DATA / "clean" / f"zp_{a.tag}"
    if tag_dir.exists():
        sys.exit(f"{tag_dir} exists; outputs are never overwritten")
    tag_dir.mkdir(parents=True)
    stars, rows = build(tag_dir, a.workers)
    rep = {"n_controls": len(stars), "n_rows": len(rows), "n_exposures": int(rows.ekey.nunique())}
    print(f"{len(stars):,} controls, {len(rows):,} rows, {rep['n_exposures']:,} exposures", flush=True)

    cov = rows[rows.covered]
    rep["false_faint_rate"] = {
        "missed_per_covered": float(cov.missed.mean()),
        "faint_det_per_usable_det": float(rows.loc[rows.use & rows.det, "faint"].mean()),
        "missed_or_faint_per_covered": float((cov.missed | cov.faint).mean())}
    ex = exposure_table(rows)
    ex.to_parquet(tag_dir / "exposures.parquet", index=False)
    judged = ex[ex.n_cov >= 5]
    rep["exposures"] = {"n_with_5_covered": len(judged), "n_bad": int(ex.bad.sum()),
                        "bad_frac_of_judged": float(judged.bad.mean()) if len(judged) else np.nan,
                        "median_abs_med_resid_n_good_ge5": float(ex.loc[ex.n_good >= 5, "med_resid"].abs().median())}
    bad_keys = set(ex.loc[ex.bad, "ekey"])
    cov2 = cov[~cov.ekey.isin(bad_keys)]
    rep["false_faint_rate"]["missed_or_faint_per_covered_bad_exposures_dropped"] = float((cov2.missed | cov2.faint).mean())
    by_series = (cov.assign(mf=cov.missed | cov.faint).groupby("series", observed=True)
                 .agg(n=("mf", "size"), rate=("mf", "mean")).query("n >= 2000").sort_values("rate"))
    by_series.to_csv(tag_dir / "false_faint_by_series.csv")
    print(json.dumps(rep, indent=1, default=float), flush=True)

    pc = pair_corr(stars, rows)
    pc.to_csv(tag_dir / "corr.csv", index=False)
    rep["corr"] = pc.to_dict(orient="records")
    print(pc.round(3).to_string(index=False), flush=True)

    ls = []
    for R in ZP_RADII:
        lr = loo(stars, rows, R)
        ls.append(lr)
        j = lr.dropna(subset=["sig_after"])
        print(f"R={R:3d}': {len(j):,} controls with a zero point; median scatter {j.sig_before.median():.3f} -> "
              f"{j.sig_after.median():.3f}; better for {(j.sig_after < j.sig_before).mean():.0%}; "
              f"false-faint rate change {-j.faint_rate_drop.mean():+.4f}", flush=True)
        rep.setdefault("loo", []).append({"radius": R, "n": len(j), "sig_before": float(j.sig_before.median()),
                                          "sig_after": float(j.sig_after.median()),
                                          "frac_better": float((j.sig_after < j.sig_before).mean()),
                                          "faint_rate_change": float(-j.faint_rate_drop.mean())})
    pd.concat(ls).to_csv(tag_dir / "loo.csv", index=False)
    with open(tag_dir / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"-> {tag_dir}")


if __name__ == "__main__":
    main()
