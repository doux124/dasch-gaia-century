import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from injection import SE_CENS, SE_DURS, load_control
from single_event_v2 import COVER, FADE, n_series

HOME = pathlib.Path.home() / "r1-gaia-data"
DATA = HOME / "dasch"
MAX_WIN = 5


def covered(c, ref):
    cc = c[c.use.values & (c.lim.values >= ref + COVER)].sort_values("year").reset_index(drop=True)
    faint = (~cc.det.values) | (cc.mag.values > ref + FADE)
    return cc, faint


def all_windows(y, f):
    cf = np.concatenate([[0.0], np.cumsum(f.astype(float))])
    n, ft = len(y), cf[-1]
    rows = []
    for dur in SE_DURS:
        lo = np.searchsorted(y, SE_CENS - dur / 2, "left")
        hi = np.searchsorted(y, SE_CENS + dur / 2, "right")
        n_in = hi - lo
        k = cf[hi] - cf[lo]
        n_out = n - n_in
        with np.errstate(divide="ignore", invalid="ignore"):
            p0 = (ft - k + 1) / (n_out + 2)
            z = (k - n_in * p0) / np.sqrt(n_in * p0 * (1 - p0))
        z[(n_in < 10) | (n_out < 50)] = -np.inf
        rows.append(pd.DataFrame({"dur": dur, "cen": SE_CENS, "z": z, "n_in": n_in, "k": k.astype(int), "p0": p0}))
    return pd.concat(rows, ignore_index=True)


def depth_info(cc, ref, cen, dur):
    m = np.abs(cc.year.values - cen) <= dur / 2
    w = cc[m]
    det = w.det.values
    dmag = w.mag.values[det] - ref
    return {"n_det_in": int(det.sum()), "frac_nondet_in": float(1 - det.mean()) if len(w) else np.nan,
            "med_dmag_det_in": float(np.median(dmag)) if len(dmag) else np.nan,
            "med_margin_nondet_in": float(np.median(w.lim.values[~det] - ref)) if (~det).any() else np.nan,
            "series_in": ",".join(sorted(set(w.series.astype(str))))}


def job(args):
    name, thr = args
    try:
        c, ref = load_control(name)
    except Exception as e:
        return {"id": name, "error": str(e)[:120]}, []
    cc, f = covered(c, ref)
    y, ser = cc.year.values, cc.series.astype(str).values
    rec = {"id": name, "error": "", "ref": ref, "n_cov": len(cc), "frac_faint_all": float(f.mean()) if len(f) else np.nan,
           "year_min": float(y.min()) if len(y) else np.nan, "year_max": float(y.max()) if len(y) else np.nan}
    if len(cc) < 60:
        rec.update(z=-np.inf, cen=np.nan, dur=np.nan, n_in=0, k=0, p0=np.nan, n_series=0, n_win_pass=0)
        return rec, []
    w = all_windows(y, f)
    b = w.loc[w.z.idxmax()]
    rec.update(z=float(b.z), cen=float(b.cen), dur=float(b.dur), n_in=int(b.n_in), k=int(b.k), p0=float(b.p0),
               n_series=n_series(y, f, ser, b.cen, b.dur))
    rec.update(depth_info(cc, ref, b.cen, b.dur))
    kept = []
    for r in w[w.z >= thr].sort_values("z", ascending=False).head(400).itertuples():
        if any(abs(r.cen - q["cen"]) <= (r.dur + q["dur"]) / 2 for q in kept):
            continue
        ns = n_series(y, f, ser, r.cen, r.dur)
        if ns < 2:
            continue
        kept.append({"id": name, "z": float(r.z), "cen": float(r.cen), "dur": float(r.dur), "n_in": int(r.n_in),
                     "k": int(r.k), "n_series": ns, **depth_info(cc, ref, r.cen, r.dur)})
        if len(kept) >= MAX_WIN:
            break
    rec["n_win_pass"] = len(kept)
    return rec, kept


def plot(r, rank, od):
    c, ref = load_control(r.id)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    top = c[c.det].series.astype(str).value_counts().index[:6]
    for ax, (x0, x1) in zip(axs, [(1885, 1995), (r.cen - 3 * r.dur - 2, r.cen + 3 * r.dur + 2)]):
        u = c[c.use & ~c.det & (c.lim >= ref + COVER)]
        ax.plot(u.year, u.lim, "v", ms=2.5, color="0.75", zorder=1, label="covered non-detection (limit)")
        for i, s in enumerate(top):
            d = c[c.use & c.det & (c.series.astype(str) == s)]
            ax.plot(d.year, d.mag, ".", ms=2.5, color=f"C{i}", label=s, zorder=2)
        d = c[c.use & c.det & ~c.series.astype(str).isin(top)]
        ax.plot(d.year, d.mag, ".", ms=2.5, color="k", label="other", zorder=2)
        ax.axhline(ref, color="k", lw=0.6)
        ax.axhline(ref + FADE, color="k", lw=0.6, ls=":")
        ax.axvspan(r.cen - r.dur / 2, r.cen + r.dur / 2, color="C3", alpha=0.15)
        ax.set_xlim(x0, x1)
        ax.set_ylim(ref + 3.0, ref - 1.5)
        ax.tick_params(labelsize=7)
    axs[0].legend(fontsize=5, ncol=4, loc="lower left")
    axs[0].set_title(f"#{rank} {r.id}  z {r.z:.1f}  {r.cen:.2f} ({r.dur:g} yr)  {r.k}/{r.n_in} faint, "
                     f"{r.n_series} series  windows {r.n_win_pass}  G {r.median_mag_g_fov:.2f} dip {r.depth_g:.2f}"
                     f"{'  YSO' if r.is_yso else ''}", fontsize=7)
    fig.tight_layout()
    fig.savefig(od / f"{rank:03d}_{r.id}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-plots", type=int, default=80)
    a = ap.parse_args()
    od = DATA / "search" / f"a2_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    null = json.loads((DATA / "clean" / "se2_v3x_2026-12-05" / "report.json").read_text())["v1"]["two_series"]
    thr = float(null["thr_far_1pct"])
    t = pd.read_csv(DATA / "targets" / "tier_a2_2026-12-02.csv")
    s = pd.read_parquet(DATA / "clean" / "summary_v1_2026-12-04.parquet")
    u = s[(s.n_det_good >= 50) & (s.n_decades5 >= 4) & (s.error.fillna("") == "") & s.id.isin(t.id)]
    ids = list(u.id)
    print(f"{len(ids):,} usable Tier A2 stars; threshold z >= {thr:.2f} with n_series >= 2", flush=True)
    od.mkdir(parents=True)
    recs, wins = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (rec, kept) in enumerate(ex.map(job, [(x, thr) for x in ids], chunksize=8)):
            recs.append(rec)
            wins.extend(kept)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1:,} done", flush=True)
    st = pd.DataFrame(recs)
    g = pd.read_parquet(HOME / "gaia_dr4" / "tier_a2_sel_2026-12-02.parquet")
    g["id"] = "gdr4_" + g.source_id.astype(str)
    st = st.merge(t[["id", "ra", "dec"]], on="id", how="left").merge(
        g[["id", "median_mag_g_fov", "depth_g", "k_eff", "is_yso", "in_vari_classifier_result", "time_duration_g_fov",
           "rank"]].rename(columns={"rank": "gaia_rank"}), on="id", how="left")
    st["pass"] = (st.z >= thr) & (st.n_series >= 2)
    st.to_parquet(od / "stars.parquet", index=False)
    pd.DataFrame(wins).to_parquet(od / "windows.parquet", index=False)
    cand = st[st["pass"]].sort_values("z", ascending=False).reset_index(drop=True)
    cand.index += 1
    cand.round(4).to_csv(od / "candidates.csv", index_label="rank")
    ok = st[st.error == ""]
    rep = {"n_usable": len(ids), "n_errors": int((st.error != "").sum()), "threshold_z": thr,
           "n_pass": int(st["pass"].sum()), "expected_false_pass": 0.01 * len(ok),
           "pass_by_decade": (cand.cen // 10 * 10).value_counts().sort_index().to_dict(),
           "null_false_alarm_decades_controls": null["false_alarm_decades"],
           "pass_n_windows": cand.n_win_pass.value_counts().sort_index().to_dict(),
           "pass_yso": int(cand.is_yso.fillna(False).astype(bool).sum()),
           "pass_by_gaia_class": cand.in_vari_classifier_result.fillna("none").value_counts().to_dict()}
    with open(od / "report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))
    show = ["id", "z", "cen", "dur", "n_in", "k", "n_series", "n_win_pass", "frac_nondet_in", "med_dmag_det_in",
            "med_margin_nondet_in", "frac_faint_all", "median_mag_g_fov", "depth_g", "is_yso", "in_vari_classifier_result"]
    print(cand[show].head(60).round(2).to_string())
    dd = od / "diag"
    dd.mkdir()
    for rank, r in cand.head(a.n_plots).iterrows():
        plot(r, rank, dd)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
