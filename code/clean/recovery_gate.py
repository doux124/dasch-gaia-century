import argparse
import glob
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.timeseries import BoxLeastSquares, LombScargle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dasch_clean import JD_1900, clean

SESS = pathlib.Path.home() / "r1-gaia-data" / "dasch_sessions"
OUT = pathlib.Path.home() / "r1-gaia-data" / "dasch" / "clean"
FADE = 0.75

MIRA_EXPECT = {
    "r_aql": lambda y: 293.0 - 0.457 * (y - 1957.0),
    "w_dra": lambda y: np.interp(y, [1910.0, 1977.0], [255.0, 280.0]),
    "r_hya": lambda y: np.where(y < 1950.0, 395.0 + (495.0 - 395.0) * (1950.0 - y) / 180.0, 395.0),
    "t_umi": lambda y: np.where(y < 1968.0, 315.0, np.nan),
}
MIRAS_REPORT_ONLY = ["lx_cyg", "bh_cru"]


def _col(t, name, dtype=float):
    c = t[name]
    v = getattr(c, "jd", None)
    if v is not None:
        return np.asarray(v, dtype=float)
    v = getattr(c, "value", c)
    return np.ma.filled(np.ma.asarray(v).astype(dtype), np.nan if dtype is float else 0)


def read_session(name):
    t = Table.read(glob.glob(str(SESS / name / "lightcurves" / "*.ecsv"))[0])
    ref = np.ma.filled(np.ma.asarray(t["ref_number"]).astype(float), np.nan)
    d = pd.DataFrame({"jd": _col(t, "time"), "series": np.asarray(t["series"]).astype(str),
                      "plate": np.asarray(t["platenum"]), "mos": np.asarray(t["mosnum"]),
                      "sol": np.asarray(t["solnum"]), "exp": np.asarray(t["expnum"]),
                      "lim": _col(t, "limiting_mag_local"), "ref": ref, "mag": _col(t, "magcal_magdep"),
                      "cal_rms": _col(t, "magcal_magdep_rms"), "err": _col(t, "magcal_local_error"),
                      "aflags": _col(t, "aflags"), "bflags": _col(t, "bflags"),
                      "bin_reject": _col(t, "local_bin_reject_flag")})
    d = d[~(np.ma.filled(np.ma.asarray(d["sol"]).astype(float), 0) >= 1)].reset_index(drop=True)
    d["det"] = np.isfinite(d["ref"]) & np.isfinite(d["mag"])
    d["year"] = 1900.0 + (d["jd"] - JD_1900) / 365.25
    return d


def load(name, strict):
    d = read_session(name)
    first = clean(d, 99.0)
    good = first[first.use & first.det & ~first.near_lim]
    ref = float(good.mag.median())
    c = clean(d, ref)
    keep = c.strict if strict else c.use
    return c, ref, c[keep & c.det], c[c.informative]


def test_ee_cep(name, strict, ax):
    c, ref, det, ul = load(name, strict)
    out = {"ref_mag": ref, "n_det": len(det), "n_ul_inform": len(ul)}
    durations = [15.0, 30.0, 60.0, 90.0]
    for label, df, uldf in (("det", det, ul.iloc[:0]),):
        t = np.concatenate([df.jd.values, uldf.jd.values])
        mag = np.concatenate([df.mag.values, uldf.lim.values])
        err = np.concatenate([df.err.values, np.full(len(uldf), 0.2)])
        flux = 10 ** (-0.4 * (mag - ref))
        bls = BoxLeastSquares(t, flux, dy=flux * err * 0.921)
        periods = np.exp(np.linspace(np.log(300.0), np.log(15000.0), 60000))
        r = bls.power(periods, durations, objective="snr")
        i = int(np.argmax(r.power))
        top = periods[np.argsort(r.power)[::-1]]
        near = np.abs(periods / 2049.9 - 1) < 0.01
        rank = int(np.where(np.isin(top, periods[near]))[0][0]) + 1
        out[label] = {"best_period_d": float(periods[i]), "best_depth_flux": float(r.depth[i]),
                      "best_duration_d": float(r.duration[i]), "rank_of_2049.9": rank,
                      "pass": bool(abs(periods[i] / 2049.9 - 1) < 0.01)}
        ax[1].plot(periods, r.power, lw=0.5)
        ax[1].axvline(2049.9, color="r", lw=0.6, ls=":")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("trial period (d)")
        ax[1].set_ylabel("BLS SNR (detections)")
    out["pass"] = out["det"]["pass"]
    return out, c, ref, det, ul


def test_single_event(name, strict, ax, window_ok=(1941.0, 1947.0)):
    c, ref, det, ul = load(name, strict)
    use = pd.concat([det.assign(faint=det.mag > ref + FADE), ul.assign(faint=True)]).sort_values("year")
    y, f = use.year.values, use.faint.values.astype(float)
    best = (-np.inf, None, None, 0, 0)
    for dur in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        for cen in np.arange(1885.0, 1995.0, 0.25):
            inside = np.abs(y - cen) <= dur / 2
            n_in = int(inside.sum())
            if n_in < 10 or (~inside).sum() < 50:
                continue
            p0 = f[~inside].mean()
            k = f[inside].sum()
            z = (k - n_in * p0) / np.sqrt(max(n_in * p0 * (1 - p0), 1e-9))
            if z > best[0]:
                best = (float(z), float(cen), dur, n_in, int(k))
    z, cen, dur, n_in, k = best
    out = {"ref_mag": ref, "n_det": len(det), "n_ul_inform": len(ul), "best_z": z, "best_centre": cen,
           "best_duration_yr": dur, "n_in": n_in, "faint_in": k,
           "pass": bool(cen is not None and window_ok[0] <= cen <= window_ok[1])}
    yb = np.arange(1885, 1996)
    frac = [f[(y >= a) & (y < a + 1)].mean() if ((y >= a) & (y < a + 1)).sum() >= 3 else np.nan for a in yb]
    ax[1].step(yb, frac, where="post", lw=0.8)
    if cen is not None:
        ax[1].axvspan(cen - dur / 2, cen + dur / 2, color="orange", alpha=0.3)
    ax[1].set_xlabel("year")
    ax[1].set_ylabel("fraction of usable exposures faint")
    return out, c, ref, det, ul


def ls_period(df, lo, hi):
    freq = np.linspace(1 / hi, 1 / lo, 20000)
    return float(1 / freq[np.argmax(LombScargle(df.jd.values, df.mag.values, df.err.values).power(freq))])


def saturated_fraction(c):
    dd = c[c.det]
    bf = dd.bflags.fillna(0).astype(np.int64).to_numpy()
    af = dd.aflags.fillna(0).astype(np.int64).to_numpy()
    sat = ((bf >> 2) | (bf >> 10) | (bf >> 20) | (af >> 29)) & 1
    return float(sat.mean()) if len(dd) else np.nan


def test_mira(name, strict, ax):
    c, ref, det, ul = load(name, strict)
    expect = MIRA_EXPECT.get(name)
    p_century = ls_period(det, 150.0, 800.0)
    sat = saturated_fraction(c)
    blocks = []
    for start in range(1880, 1990, 10):
        b = det[(det.year >= start) & (det.year < start + 20)]
        if len(b) < 40:
            continue
        p = ls_period(b, 0.75 * p_century, 1.25 * p_century)
        mid = start + 10.0
        e = float(expect(mid)) if expect is not None else np.nan
        ok = bool(np.isfinite(e) and abs(p - e) <= max(10.0, 0.03 * e)) if np.isfinite(e) else None
        blocks.append({"mid_year": mid, "n": len(b), "period_d": p, "expected_d": e, "ok": ok})
    judged = [bk for bk in blocks if bk["ok"] is not None]
    frac_ok = float(np.mean([bk["ok"] for bk in judged])) if judged else np.nan
    out = {"ref_mag": ref, "n_det": len(det), "n_ul_inform": len(ul), "century_period_d": p_century,
           "saturated_frac": sat, "blocks": blocks, "frac_ok": frac_ok,
           "pass": (bool(frac_ok >= 0.75) if judged and sat <= 0.5 else None)}
    if blocks:
        ax[1].plot([bk["mid_year"] for bk in blocks], [bk["period_d"] for bk in blocks], "o-", ms=3, label="plates")
        if expect is not None:
            yy = np.linspace(1890, 1990, 200)
            ax[1].plot(yy, expect(yy), "r:", label="published")
        ax[1].legend(fontsize=6)
    ax[1].set_xlabel("block centre (year)")
    ax[1].set_ylabel("period (d)")
    return out, c, ref, det, ul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--strict", action="store_true", help="use only detections free of the soft flags")
    a = ap.parse_args()
    od = OUT / f"gate_{a.tag}{'_strict' if a.strict else ''}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    od.mkdir(parents=True)
    tests = [("ee_cep", test_ee_cep), ("tyc_2505-672-1", test_single_event)]
    tests += [(m, test_mira) for m in list(MIRA_EXPECT) + MIRAS_REPORT_ONLY]
    results = {}
    for name, fn in tests:
        fig, ax = plt.subplots(2, 1, figsize=(7, 5))
        out, c, ref, det, ul = fn(name, a.strict, ax)
        ax[0].plot(det.year, det.mag, ".", ms=1.5, label=f"detections ({len(det)})")
        ax[0].plot(ul.year, ul.lim, "v", ms=1.5, color="0.6", label=f"informative upper limits ({len(ul)})")
        ax[0].axhline(ref, color="k", lw=0.5)
        ax[0].invert_yaxis()
        ax[0].set_ylabel("B (APASS-calibrated)")
        ax[0].legend(fontsize=6, loc="lower left")
        ax[0].set_title(f"{name}: {'PASS' if out['pass'] else ('report only' if out['pass'] is None else 'FAIL')}",
                        fontsize=8)
        fig.tight_layout()
        fig.savefig(od / f"{name}.png", dpi=130)
        plt.close(fig)
        results[name] = out
        brief = {k: v for k, v in out.items() if k != "blocks"}
        print(f"{name}: {'PASS' if out['pass'] else ('report' if out['pass'] is None else 'FAIL')}  {brief}")
        for bk in out.get("blocks", []):
            print(f"    {bk['mid_year']:.0f}: n={bk['n']:4d} P={bk['period_d']:6.1f}  expected {bk['expected_d']:6.1f}  "
                  f"{'ok' if bk['ok'] else ('-' if bk['ok'] is None else 'off')}")
    with open(od / "gate.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
