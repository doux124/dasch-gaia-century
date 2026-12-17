import argparse

import numpy as np
import pandas as pd

import ml_common as mc
from ml_eb import load_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-tag", default="v1")
    ap.add_argument("--plate-tag", default="v1")
    a = ap.parse_args()
    eb = pd.read_parquet(mc.DATA / "search" / "eb_v1_2026-12-06" / "stars.parquet")
    eb = eb[eb.pass_b | eb.pass_m].copy()
    eb["P"] = np.where(eb.pass_b, eb.P_b, eb.P_m)
    stars = pd.read_parquet(mc.ML / f"rows_{a.rows_tag}" / "stars.parquet")
    eb = eb.merge(stars[["id", "sid"]], on="id")
    rows = load_rows(eb.sid.values, a.rows_tag, a.plate_tag)
    out = []
    for _, e in eb.iterrows():
        g = rows.get(int(e.sid))
        if g is None:
            continue
        t = g.jd.values - mc.JD_GAIA
        x = (t - e.T0) / e.P - e.phi_e
        ph = np.abs(x - np.rint(x))
        cov = g.lim.values >= e.ref + mc.COVER
        faint = cov & (~g.det.values | (g.mag.values > e.ref + mc.FADE))
        ins = ph < e.dur / 2
        near = (ph >= e.dur / 2) & (ph < 1.5 * e.dur)
        p = g.p_faint.values
        q50 = g.q50.values.astype(float)
        off = np.clip(g.mag.values.astype(float) - e.ref, -1.0, 1.5)
        for lab, m in (("in", ins & cov), ("out", ~ins & cov), ("near", near & cov)):
            dm = m & g.det.values
            out.append({"id": e.id, "where": lab, "n": int(m.sum()), "faint": float(faint[m].mean()) if m.any() else np.nan,
                        "n_det": int(dm.sum()), "q50": float(q50[dm].mean()) if dm.any() else np.nan,
                        "off": float(off[dm].mean()) if dm.any() else np.nan,
                        "p": float(p[m].mean()) if m.any() else np.nan,
                        "p_det_rows": float(p[m & g.det.values].mean()) if (m & g.det.values).any() else np.nan,
                        "p_nondet_rows": float(p[m & ~g.det.values].mean()) if (m & ~g.det.values).any() else np.nan})
    d = pd.DataFrame(out)
    d.to_csv(mc.ML / f"plate_{a.plate_tag}" / "leak_check.csv", index=False)
    w = d.pivot(index="id", columns="where", values=["faint", "p", "n", "p_nondet_rows", "p_det_rows"])
    ok = (w["n"]["in"] >= 5) & (w["n"]["out"] >= 50)
    w = w[ok]
    print(f"{len(w)} binaries with >= 5 covered plates in eclipse")
    print("median faint fraction  in / near / out:", *[round(float(w['faint'][k].median()), 3) for k in ("in", "near", "out")])
    print("median mean p_faint    in / near / out:", *[round(float(w['p'][k].median()), 3) for k in ("in", "near", "out")])
    print("median p, non-detected rows in / out:", *[round(float(w['p_nondet_rows'][k].median()), 3) for k in ("in", "out")])
    print("median p, detected rows     in / out:", *[round(float(w['p_det_rows'][k].median()), 3) for k in ("in", "out")])
    dp = (w["p"]["in"] - w["p"]["out"])
    print("p_in - p_out: median", round(float(dp.median()), 4), " 16-84%:", np.round(dp.quantile([0.16, 0.84]).values, 4))
    df = (w["faint"]["in"] - w["faint"]["out"])
    print("faint_in - faint_out: median", round(float(df.median()), 4))
    wq = d.pivot(index="id", columns="where", values=["q50", "off", "n_det"])
    okq = (wq["n_det"]["in"] >= 5) & (wq["n_det"]["out"] >= 50)
    wq = wq[okq]
    dq, do = wq["q50"]["in"] - wq["q50"]["out"], wq["off"]["in"] - wq["off"]["out"]
    print(f"{len(wq)} binaries with >= 5 covered detections in eclipse")
    print("detections, observed offset in - out: median", round(float(do.median()), 4), " 16-84%:",
          np.round(do.quantile([0.16, 0.84]).values, 4))
    print("detections, predicted q50 in - out:   median", round(float(dq.median()), 4), " 16-84%:",
          np.round(dq.quantile([0.16, 0.84]).values, 4))
    print("share of the observed shift taken up by q50: median", round(float((dq / do.where(do.abs() > 0.02)).median()), 3))
    import json
    (mc.ML / f"plate_{a.plate_tag}" / "leak_check_summary.json").write_text(json.dumps({
        "n_faint": int(len(w)), "faint_in": float(w['faint']['in'].median()), "faint_out": float(w['faint']['out'].median()),
        "p_in": float(w['p']['in'].median()), "p_out": float(w['p']['out'].median()),
        "n_q50": int(len(wq)), "off_in_minus_out": float(do.median()), "q50_in_minus_out": float(dq.median()),
        "q50_in_minus_out_16_84": [float(x) for x in dq.quantile([0.16, 0.84]).values],
        "off_in_minus_out_16_84": [float(x) for x in do.quantile([0.16, 0.84]).values]}, indent=1))
    ev = pd.read_parquet(mc.ML / f"plate_{a.plate_tag}" / "eval_test_rows.parquet")
    print("test controls: mean p_ml on faint rows", round(float(ev.p_ml[ev.y == 1].mean()), 3),
          "on normal rows", round(float(ev.p_ml[ev.y == 0].mean()), 3))


if __name__ == "__main__":
    main()
