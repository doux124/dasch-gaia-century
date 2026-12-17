import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_common as mc

KNOT_YR, GP_AMP, GP_LEN = 1.5, 0.25, 10.0
AMP, SIGMA_J = 3.0, 0.02
RATES = (0.0, 3e-4, -3e-4, 1e-3, -1e-3)
ERAS = (("early", -np.inf, 1953.0), ("late", 1968.0, np.inf))
G = {}


def cycles(t0, t1, P0, rate, sigma, rng):
    starts, lens = [], []
    t = t0 - rng.uniform(0, P0)
    end = max(t1, mc.JD_1900 + 120.5 * 365.25)
    while t < end:
        y = 1900.0 + (t - mc.JD_1900) / 365.25
        L = max(P0 * (1 + rate * (y - 1940.0)) * (1 + sigma * rng.standard_normal()), 0.3 * P0)
        starts.append(t)
        lens.append(L)
        t += L
    return np.array(starts), np.array(lens)


def simulate(g, rate, seed):
    rng = np.random.default_rng(seed)
    P0 = float(rng.uniform(150.0, 600.0))
    st, ln = cycles(g.jd.min(), g.jd.max(), P0, rate, SIGMA_J, rng)
    jd = g.jd.values
    i = np.clip(np.searchsorted(st, jd, "right") - 1, 0, len(st) - 1)
    phase = (jd - st[i]) / ln[i]
    sig = AMP / 2 * (1 - np.cos(2 * np.pi * phase))
    det = g.det.values
    newmag = g.mag.values + np.where(det, sig, 0.0)
    keep = det & (newmag <= g.lim.values)
    h = g.copy()
    h["mag"] = np.where(keep, newmag, np.nan)
    h["det"] = keep
    ys = 1900.0 + (st - mc.JD_1900) / 365.25
    gg = (ys >= 2014.5) & (ys < 2020.0)
    p_gaia = float(ln[gg].mean()) if gg.any() else P0 * (1 + rate * 77)
    return h, p_gaia, P0


def fit_era(t, mag, det, lim, sig, pm, f_init, n_starts=3):
    import torch
    torch.set_num_threads(1)
    dt = torch.float64
    tm = 0.5 * (t.min() + t.max())
    span = t.max() - t.min()
    tt = torch.tensor(t - tm, dtype=dt)
    knots = np.arange(t.min() - tm, t.max() - tm + KNOT_YR * 365.25, KNOT_YR * 365.25)
    K = len(knots)
    kt = torch.tensor(knots, dtype=dt)
    dk = knots[:, None] - knots[None, :]
    Kc = GP_AMP ** 2 * np.exp(-0.5 * (dk / (GP_LEN * 365.25)) ** 2) + 1e-6 * np.eye(K)
    Kinv = torch.tensor(np.linalg.inv(Kc), dtype=dt)
    j = np.clip(np.searchsorted(knots, t - tm) - 1, 0, K - 2)
    w1 = (t - tm - knots[j]) / (knots[j + 1] - knots[j])
    Wm = np.zeros((len(t), K))
    Wm[np.arange(len(t)), j] = 1 - w1
    Wm[np.arange(len(t)), j + 1] = w1
    Wt = torch.tensor(Wm, dtype=dt)
    tau = tt / (30 * 365.25)
    D = torch.tensor(det)
    y = torch.tensor(np.where(det, mag, 0.0), dtype=dt)
    L = torch.tensor(np.where(det, 0.0, lim), dtype=dt)
    S = torch.tensor(sig, dtype=dt)
    PM = torch.tensor(np.clip(pm, 1e-4, 0.5), dtype=dt)
    m_med = float(np.median(mag[det]))
    normal = torch.distributions.Normal(torch.tensor(0.0, dtype=dt), torch.tensor(1.0, dtype=dt))
    student = torch.distributions.StudentT(torch.tensor(4.0, dtype=dt))
    span_t = torch.tensor(span, dtype=dt)

    def unpack(x):
        return x[0], x[1:K + 1], x[K + 1:K + 5], x[K + 5], x[K + 6], x[K + 7], x[K + 8]

    def model(x):
        dlogf, dphi, ab, m0, m1, g1, lsint = unpack(x)
        f = f_init * torch.exp(dlogf)
        phi = tt * f + Wt @ dphi
        c1, s1 = torch.cos(2 * np.pi * phi), torch.sin(2 * np.pi * phi)
        c2, s2 = torch.cos(4 * np.pi * phi), torch.sin(4 * np.pi * phi)
        T = ab[0] * c1 + ab[1] * s1 + ab[2] * c2 + ab[3] * s2
        return m0 + m1 * tau + (1 + g1 * tau) * T, f, dphi, lsint

    def loss(x):
        mm, f, dphi, lsint = model(x)
        s = torch.sqrt(S ** 2 + torch.exp(2 * lsint))
        ld = student.log_prob((y - mm) / s) - torch.log(s)
        lu = torch.log(PM + (1 - PM) * normal.cdf((mm - L) / s))
        ll = torch.where(D, ld, lu).sum()
        prior = 0.5 * dphi @ Kinv @ dphi + 0.5 * (x[K + 5] / 0.5) ** 2 + 0.5 * (x[K + 6] / 0.5) ** 2 \
            + 0.5 * (lsint + 1.5) ** 2
        return -(ll) + prior

    seg = np.clip(np.searchsorted(knots, (t - tm)[det], "right") - 1, 0, K - 2)
    wk = np.bincount(seg, minlength=K - 1) / max(det.sum(), 1)
    Wk = torch.tensor(wk / np.diff(knots), dtype=dt)

    def fbar(x):
        dlogf, dphi = x[0], x[1:K + 1]
        f = f_init * torch.exp(dlogf)
        return f + (Wk * (dphi[1:] - dphi[:-1])).sum()

    def fbar_end(x):
        dlogf, dphi = x[0], x[1:K + 1]
        f = f_init * torch.exp(dlogf)
        return f + (dphi[-1] - dphi[0]) / torch.tensor(knots[-1] - knots[0], dtype=dt)

    best = None
    for st_ in range(n_starts):
        x0 = np.zeros(K + 9)
        x0[0] = (0.0, 0.004, -0.004)[st_]
        ph = (t - tm) * f_init * np.exp(x0[0])
        A = np.stack([np.cos(2 * np.pi * ph), np.sin(2 * np.pi * ph), np.cos(4 * np.pi * ph), np.sin(4 * np.pi * ph),
                      np.ones_like(ph)], 1)[det]
        coef = np.linalg.lstsq(A, mag[det], rcond=None)[0]
        x0[K + 1:K + 5] = coef[:4]
        x0[K + 5] = coef[4]
        x0[K + 8] = np.log(0.2)
        x = torch.tensor(x0, dtype=dt, requires_grad=True)
        opt = torch.optim.LBFGS([x], lr=1, max_iter=600, line_search_fn="strong_wolfe", tolerance_grad=1e-7)

        def closure():
            opt.zero_grad()
            lo = loss(x)
            lo.backward()
            return lo
        try:
            opt.step(closure)
            v = float(loss(x).detach())
        except Exception:
            continue
        if np.isfinite(v) and (best is None or v < best[0]):
            best = (v, x.detach().clone())
    if best is None:
        return None
    x = best[1].clone().requires_grad_(True)
    H = torch.autograd.functional.hessian(loss, x)
    gfb = torch.autograd.grad(fbar(x), x)[0]
    try:
        Hn = H.detach().numpy()
        cov = np.linalg.inv(Hn + 1e-9 * np.eye(len(Hn)))
        var = float(gfb.numpy() @ cov @ gfb.numpy())
    except np.linalg.LinAlgError:
        var = np.nan
    fb = float(fbar(x).detach())
    fb_end = float(fbar_end(x).detach())
    with torch.no_grad():
        dlogf, dphi = x[0], x[1:K + 1]
        f0 = float(f_init * torch.exp(dlogf))
        fk = f0 + np.gradient(dphi.numpy(), knots)
    amp = float(torch.sqrt(x[K + 1] ** 2 + x[K + 2] ** 2))
    return {"fbar": fb, "fbar_se": np.sqrt(var) if var > 0 else np.nan, "fbar_end": fb_end, "loss": best[0], "amp1": amp,
            "s_int": float(torch.exp(x[K + 8].detach())), "n_knots": K,
            "x": x.detach().numpy().copy(), "knots": knots, "tm": tm, "f_init": f_init}, (knots + tm, 1 / fk)


def model_mag(res, t):
    x, knots, tm, f_init = res["x"], res["knots"], res["tm"], res["f_init"]
    K = len(knots)
    dlogf, dphi, ab, m0, m1, g1 = x[0], x[1:K + 1], x[K + 1:K + 5], x[K + 5], x[K + 6], x[K + 7]
    tt = t - tm
    phi = tt * f_init * np.exp(dlogf) + np.interp(tt, knots, dphi)
    tau = tt / (30 * 365.25)
    T = ab[0] * np.cos(2 * np.pi * phi) + ab[1] * np.sin(2 * np.pi * phi) + ab[2] * np.cos(4 * np.pi * phi) \
        + ab[3] * np.sin(4 * np.pi * phi)
    return m0 + m1 * tau + (1 + g1 * tau) * T


def measure_gp(g, f_gaia):
    from mira_lib import epoch_period
    yr = 1900 + (g.jd.values - mc.JD_1900) / 365.25
    det = g.det.values
    sig = np.maximum((g.q84.values - g.q16.values) / 2, 0.03)
    sig = np.where(det, sig, 0.1)
    out, curves = {}, {}
    rng = np.random.default_rng(0)
    for lab, a, b in ERAS:
        m = (yr >= a) & (yr < b)
        md = m & det
        if md.sum() < 40:
            continue
        p_ls = epoch_period(g.jd.values[md], g.mag.values[md].astype(float),
                            np.maximum(g.err.values[md].astype(float), 0.05), 1 / f_gaia, rng, n_boot=1)[0]
        r = fit_era(g.jd.values[m], g.mag.values[m], det[m], g.lim.values[m], sig[m], g.p_faint.values[m], 1 / p_ls)
        if r is None:
            continue
        res, cur = r
        out.update({f"gp_P_{lab}": 1 / res["fbar"], f"gp_Pse_{lab}": res["fbar_se"] / res["fbar"] ** 2,
                    f"gp_Y_{lab}": float(np.median(yr[md])), f"gp_amp_{lab}": res["amp1"],
                    f"gp_sint_{lab}": res["s_int"], f"ls_P_{lab}": p_ls, f"gp_Pend_{lab}": 1 / res["fbar_end"]})
        curves[lab] = cur
    if "gp_P_early" in out and "gp_P_late" in out:
        dY = out["gp_Y_late"] - out["gp_Y_early"]
        out["rate_gp"] = np.log(out["gp_P_late"] / out["gp_P_early"]) / dY
        se = np.sqrt((out["gp_Pse_early"] / out["gp_P_early"]) ** 2 + (out["gp_Pse_late"] / out["gp_P_late"]) ** 2) / dY
        out["rate_gp_se"] = se
        out["z_gp"] = out["rate_gp"] / se if se > 0 else np.nan
    return out, curves


def run_plan(a, od):
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    use = stars[stars.usable & (stars.err == "") & (stars.tier == "D") & ~stars.train]
    rows = []
    for i, s in enumerate(use.sid.values[:a.n_sim]):
        for rate in RATES:
            rows.append({"set": "sim", "sid": int(s), "rate_inj": rate, "seed": 70_000 + 10 * i + RATES.index(rate),
                         "p_gaia": np.nan})
    st = pd.read_parquet(mc.DATA / "search" / f"mira_{a.mira_tag}" / "stars.parquet")
    sys.path.insert(0, str(mc.CODE / "search"))
    from mira_rank_v2 import reliable
    for era in ("early", "late"):
        st[f"rel_{era}"] = reliable(st, era)
    st["both"] = st.rel_early & st.rel_late
    base = st[(st.error.fillna("") == "") & st.mira_like & (st.sat_frac <= 0.5) & (st.n_series20 >= 2)
              & (st.gaia_rel_err < 0.02)]
    sid_of = dict(zip(stars.id, stars.sid))
    for _, r in base.iterrows():
        rows.append({"set": "real", "sid": int(sid_of.get(r.id, -1)), "rate_inj": np.nan, "seed": 0,
                     "p_gaia": float(r.p_gaia), "id": r.id, "paper_both": bool(r.both),
                     "paper_rate_dd": float(np.log(r.P_late / r.P_early) / (r.Y_late - r.Y_early)) if r.both else np.nan})
    t = pd.DataFrame(rows)
    t = t[t.sid >= 0].reset_index(drop=True)
    t["task"] = np.arange(len(t))
    t.to_parquet(od / "tasks.parquet", index=False)
    print(t.groupby(["set", "rate_inj"], dropna=False).size(), f"\nreal base set: {len(base)}, both eras reliable: "
          f"{int(base.both.sum())}")


def task_job(task):
    from mira_lib import measure_v2
    g = G["rows"].get(int(task["sid"]))
    if g is None:
        return None
    rec = {"task": int(task["task"])}
    try:
        if task["set"] == "sim":
            g, p_gaia, P0 = simulate(g, task["rate_inj"], int(task["seed"]))
            rec["P0"] = P0
        else:
            p_gaia = task["p_gaia"]
        rec["p_gaia"] = p_gaia
        d = g[g.det]
        if len(d) < 60:
            rec["error"] = "under 60 detections"
            return rec, {}
        if G["v2_only"] and task["set"] == "real":
            rec["error"] = ""
            return rec, {}
        n_boot, spread = (200, "all") if G["spread_all"] else (200, "mad") if G["robust"] else (20, "sd")
        v2 = measure_v2(d.jd.values, d.mag.values.astype(float), np.maximum(d.err.values.astype(float), 0.05),
                        p_gaia, int(task["seed"]), n_boot, spread)
        rec.update({f"v2_{k}": v for k, v in v2.items()})
        curves = {}
        if not G["v2_only"]:
            out, curves = measure_gp(g, 1 / p_gaia)
            rec.update(out)
        rec["error"] = ""
    except Exception as ex:
        rec["error"] = str(ex)[:100]
        curves = {}
    return rec, curves


def run_fit(a, od):
    from ml_eb import load_rows
    t = pd.read_parquet(od / "tasks.parquet")
    t = t[t.task % a.nparts == a.part]
    if a.limit:
        t = t.groupby(["set", "rate_inj"], dropna=False).head(a.limit)
    fo = od / f"fit_{a.part:03d}.parquet"
    if fo.exists():
        sys.exit(f"{fo} exists")
    G["rows"] = load_rows(t.sid.unique(), a.rows_tag, a.plate_tag)
    G["robust"], G["v2_only"], G["spread_all"] = a.robust, a.v2_only, a.spread_all
    print(f"part {a.part}: {len(t)} tasks; two-era spread "
          f"{'SD, MAD and central 90% of 200' if a.spread_all else '1.4826 MAD of 200' if a.robust else 'SD of 20'} "
          f"bootstrap periods{'; two-era method only' if a.v2_only else ''}", flush=True)
    recs, curves = [], {}
    tasks = t.to_dict("records")
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork"))
        it = ex.map(task_job, tasks, chunksize=2)
    else:
        ex, it = None, map(task_job, tasks)
    for i, res in enumerate(it):
        if res is None:
            continue
        rec, cur = res
        recs.append(rec)
        if tasks[i]["set"] == "real":
            for lab, (kt, pk) in cur.items():
                curves[f"{rec['task']}_{lab}_t"], curves[f"{rec['task']}_{lab}_P"] = kt, pk
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} done", flush=True)
    if ex is not None:
        ex.shutdown()
    pd.DataFrame(recs).to_parquet(fo, index=False)
    if not a.v2_only:
        np.savez_compressed(od / f"curves_{a.part:03d}.npz", **curves)
    print(f"-> {fo}", flush=True)


def run_report(a, od):
    t = pd.read_parquet(od / "tasks.parquet")
    f = pd.concat([pd.read_parquet(x) for x in sorted(od.glob("fit_*.parquet"))], ignore_index=True)
    d = t.drop(columns=[c for c in f.columns if c in t.columns and c != "task"]).merge(f, on="task")
    if a.gp_from:
        go = mc.ML / f"mira_{a.gp_from}"
        to = pd.read_parquet(go / "tasks.parquet")
        fg = pd.concat([pd.read_parquet(x) for x in sorted(go.glob("fit_*.parquet"))], ignore_index=True)
        key = ["set", "sid", "rate_inj", "seed"]
        k_new, k_old = t[key].fillna({"rate_inj": -99.0}), to[key].fillna({"rate_inj": -99.0})
        assert len(t) == len(to) and (k_new.values == k_old.values).all(), "tasks differ from the GP run"
        gcols = [c for c in fg.columns if c.startswith(("gp_", "ls_", "rate_gp", "z_gp"))]
        fg = fg[["task", "error", "p_gaia"] + gcols].rename(columns={"error": "error_gp", "p_gaia": "p_gaia_gp"})
        d = d.merge(fg, on="task", how="left")
        both = d.p_gaia.notna() & d.p_gaia_gp.notna()
        assert np.allclose(d.p_gaia[both], d.p_gaia_gp[both]), "simulations differ from the GP run"
        d = d[d.error_gp.fillna("missing") == ""]
    d = d[d.error == ""]
    sys.path.insert(0, str(mc.CODE / "search"))
    if a.spread:
        for era in ("early", "late"):
            d[f"v2_boot_{era}"] = d[f"v2_boot_{a.spread}_{era}"]
    for era in ("early", "late"):
        d[f"v2_rel_{era}"] = ((d[f"v2_n2_{era}"] >= 40) & ~d[f"v2_edge_{era}"].astype(bool)
                              & (d[f"v2_ratio_{era}"] >= 1.1) & (d[f"v2_boot_{era}"] / d[f"v2_P_{era}"] < 0.01))
    d["v2_both"] = d.v2_rel_early & d.v2_rel_late
    d["rate_dd"] = np.log(d.v2_P_late / d.v2_P_early) / (d.v2_Y_late - d.v2_Y_early)
    if "gp_Pend_early" in d.columns:
        d["rate_gp_end"] = np.log(d.gp_Pend_late / d.gp_Pend_early) / (d.gp_Y_late - d.gp_Y_early)
    sim = d[d.set == "sim"]
    rep = {"n_sim": int(len(sim)), "n_real": int((d.set == "real").sum()), "spread": a.spread or "as fitted"}
    extra = (("gp_rate_end_knots", "rate_gp_end", sim.rate_gp_end.notna()),) if "rate_gp_end" in sim.columns else ()
    for meth, stat, elig in (("paper_rate_dd", "rate_dd", sim.v2_both), ("gp_rate", "rate_gp", sim.rate_gp.notna()),
                             *extra,
                             ("gp_z", "z_gp", sim.z_gp.notna()),
                             ("gp_z_on_paper_set", "z_gp", sim.v2_both & sim.z_gp.notna())):
        s = sim[elig]
        null = s[s.rate_inj == 0][stat].abs()
        thr = float(null.quantile(0.99))
        r = {"n_null": int(len(null)), "thr_abs_99": thr, "eligible_frac": float(elig.mean())}
        for rate in RATES[1:]:
            x = s[s.rate_inj == rate]
            r[f"power_{rate:+.0e}"] = float(((x[stat].abs() > thr) & (np.sign(x[stat]) == np.sign(rate))).mean())
            r[f"power_all_sims_{rate:+.0e}"] = float(((x[stat].abs() > thr) & (np.sign(x[stat]) == np.sign(rate))).sum()
                                                    / max((sim.rate_inj == rate).sum(), 1))
        if stat != "z_gp":
            r["est_over_true_1e-3"] = float((s[s.rate_inj.abs() == 1e-3][stat] / s[s.rate_inj.abs() == 1e-3].rate_inj).median())
        rep[meth] = r
    real = d[d.set == "real"].copy()
    real["paper_both"] = real.paper_both.astype(bool)
    thr_z = rep["gp_z"]["thr_abs_99"]
    real["pass_gp"] = real.z_gp.abs() > thr_z
    rk = json.loads((mc.DATA / "search" / f"mira_{a.mira_tag}" / "rank_v3.json").read_text())
    thr_dd, med_dd = rk["threshold_abs_rate_dd"], rk["pop_median_dd"]
    real["pass_paper"] = real.paper_both & ((real.paper_rate_dd - med_dd).abs() > thr_dd)
    pb = real[real.paper_both]
    rep["real"] = {"n_base": int(len(real)), "n_gp_ok": int(real.z_gp.notna().sum()),
                   "n_paper_both": int(len(pb)), "n_paper_both_gp_ok": int(pb.z_gp.notna().sum()),
                   "pass_gp_all": int(real.pass_gp.sum()), "expected_false_gp_all": 0.01 * int(real.z_gp.notna().sum()),
                   "pass_gp_on_paper_set": int(pb.pass_gp.sum()), "pass_paper": int(real.pass_paper.sum()),
                   "pass_both_methods": int((real.pass_gp & real.pass_paper).sum()),
                   "pass_gp_outside_paper_set": int((real.pass_gp & ~real.paper_both).sum()),
                   "corr_rate_gp_vs_paper_dd": float(pb[["rate_gp", "paper_rate_dd"]].corr().iloc[0, 1]),
                   "corr_recomputed_dd_vs_paper_dd": float(pb[["rate_dd", "paper_rate_dd"]].corr().iloc[0, 1])}
    cand = pd.read_csv(mc.DATA / "search" / f"mira_{a.mira_tag}" / "candidates_v3.csv")
    c46 = cand[cand.tier.isin(["A", "B", "C"])]
    real["paper_tier"] = real.id.map(dict(zip(c46.id, c46.tier)))
    real["known"] = real.id.map(dict(zip(cand.id, cand.known)))
    rep["real"]["paper46_pass_gp"] = int(real[real.paper_tier.notna()].pass_gp.sum())
    rep["real"]["paper46_n"] = int(real.paper_tier.notna().sum())
    rep["real"]["tierA_pass_gp"] = int(real[real.paper_tier == "A"].pass_gp.sum())
    real.to_csv(od / "real.csv", index=False)
    sim.to_parquet(od / "sim.parquet", index=False)
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "fit", "report"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v1")
    ap.add_argument("--n-sim", type=int, default=3000)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nparts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N tasks of each set and rate")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    ap.add_argument("--mira-tag", default="v2_2026-12-06", help="the paper's Mira search (plan, report)")
    ap.add_argument("--robust", action="store_true", help="two-era spread = 1.4826 MAD of 200 bootstrap periods")
    ap.add_argument("--v2-only", action="store_true", help="fit: two-era method on the simulations only, no GP")
    ap.add_argument("--spread-all", action="store_true", help="fit: 200 resamples, keep the SD, MAD and q90 spreads")
    ap.add_argument("--spread", default="", choices=["", "sd", "mad", "q90"], help="report: spread for the two-era rule")
    ap.add_argument("--gp-from", default="", help="report: take the GP fits from mira_<tag> (same tasks)")
    a = ap.parse_args()
    od = mc.ML / f"mira_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    {"plan": run_plan, "fit": run_fit, "report": run_report}[a.mode](a, od)


if __name__ == "__main__":
    main()
