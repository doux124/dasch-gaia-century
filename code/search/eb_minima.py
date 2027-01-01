import argparse
import hashlib
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eb_modern as em

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

HOME = pathlib.Path.home() / "r1-gaia-data"
BASE = HOME / "dasch" / "search" / "ebtiming_v5_2026-12-08"
MODERN = HOME / "dasch" / "search" / "ebmodern_v2_2026-12-08"
ECL = {
    "gdr4_5366413103505294976": ("ASAS J103333-4637.1", [("p", 0.0, 0.11), ("s", 0.5, 0.16)]),
    "gdr4_5865723839347314816": ("SY Cen", [("p", 0.0, 0.065), ("p2", 0.5, 0.065), ("s", 0.25, 0.055), ("s2", 0.75, 0.055)]),
    "gdr4_3030157873243024640": ("V571 Pup", [("p", 0.0, 0.095), ("s", 0.52, 0.20)]),
    "gdr4_2171303712731640960": ("V536 Cyg", [("p", 0.0, 0.065), ("p2", 0.5, 0.065), ("s", 0.25, 0.05), ("s2", 0.75, 0.05)]),
    "gdr4_6025203873450179328": ("V756 Sco", [("p", 0.0, 0.13), ("s", 0.5, 0.17)]),
    "gdr4_1832976460097114496": ("EX Vul", [("p", 0.0, 0.11), ("s", 0.51, 0.25)]),
}
U = np.linspace(0.03, 0.55, 60)
SEARCH = 0.4
MAX_GAP = 0.1


def tess_flux(sid, ra, dec):
    from astropy.io import fits
    parts = []
    for f in em.tess_files(em.MOD / "tess" / sid, ra, dec):
        with fits.open(f) as h:
            d = h[1].data
            t, fl, q = np.asarray(d["TIME"], float), np.asarray(d["SAP_FLUX"], float), np.asarray(d["QUALITY"])
        k = np.isfinite(t) & np.isfinite(fl) & (q == 0)
        if k.sum() < 50:
            continue
        sec = int(str(f.name).split("_s0")[1][:3]) if "_s0" in f.name else -1
        parts.append(pd.DataFrame({"t": t[k] + 2457000.0 - 2455197.5, "mag": 1.0 - fl[k] / np.median(fl[k]), "sector": sec}))
    return pd.concat(parts, ignore_index=True) if parts else None


def mirror_min(t, m, tc, w, max_gap=MAX_GAP, clip=False):
    lo, hi = tc - (SEARCH + U[-1] + 0.05) * w, tc + (SEARCH + U[-1] + 0.05) * w
    k = (t > lo) & (t < hi)
    t, m = t[k], m[k]
    if len(t) < 20 or t.min() - lo > max_gap * w or hi - t.max() > max_gap * w or np.diff(t).max() > max_gap * w:
        return None
    if clip:
        floor = np.percentile(m, 95)
        k = m < floor + max(0.5 * floor, 0.15)
        t, m = t[k], m[k]
    cs = tc + np.arange(-SEARCH, SEARCH + 1e-9, 1 / 400) * w
    u = U * w
    a = np.array([np.mean((np.interp(c + u, t, m) - np.interp(c - u, t, m)) ** 2) for c in cs])
    i = int(np.argmin(a))
    if i in (0, len(cs) - 1):
        return None
    y0, y1, y2 = a[i - 1], a[i], a[i + 1]
    den = y0 - 2 * y1 + y2
    return float(cs[i] + (0.5 * (y0 - y2) / den if den > 0 else 0.0) * (cs[1] - cs[0]))


def folded(t, m, r, ph, w_cyc, rng, n_boot=100):
    x = (t - r.T0) / r.P - r.phi_e - ph
    tau = (x - np.round(x)) * r.P
    w = w_cyc * r.P
    k = np.abs(tau) < 1.2 * w
    tau, m = tau[k], m[k]

    def one(tt, mm):
        edges = np.arange(-1.2 * w, 1.2 * w + 1e-9, w / 20)
        idx = np.digitize(tt, edges)
        bt = np.array([tt[idx == j].mean() for j in np.unique(idx)])
        bm = np.array([np.median(mm[idx == j]) for j in np.unique(idx)])
        return mirror_min(bt, bm, 0.0, w, max_gap=0.2, clip=True)

    c = one(tau, m)
    if c is None:
        return None, None, int(len(tau))
    boots = []
    for _ in range(n_boot):
        j = rng.integers(0, len(tau), len(tau))
        b = one(tau[j], m[j])
        if b is not None:
            boots.append(b)
    err = 1.4826 * np.median(np.abs(np.array(boots) - np.median(boots))) if len(boots) > 20 else np.nan
    return c, err, int(len(tau))


def year(t):
    return 2010.0 + t / 365.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = HOME / "dasch" / "search" / f"ebminima_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    st = pd.read_parquet(BASE / "stars.parquet").set_index("id")
    oc_era = pd.read_csv(MODERN / "oc.csv")
    od.mkdir(parents=True)
    rows, summ = [], []
    for n, (sid, (name, ecls)) in enumerate(ECL.items(), 1):
        r = st.loc[sid]
        rng = np.random.default_rng(SEED + int(sid[5:]))
        em.tess(sid, r.ra, r.dec)
        d = tess_flux(sid, r.ra, r.dec)
        asas = em.asas3(sid, r.ra, r.dec)
        for ecl, ph, w_cyc in ecls:
            w = w_cyc * r.P
            if d is not None:
                for sec, ds in d.groupby("sector"):
                    t, m = ds.t.values, ds.mag.values
                    x = (t - r.T0) / r.P - r.phi_e - ph
                    for k in np.unique(np.round(x)):
                        tc = r.T0 + (k + r.phi_e + ph) * r.P
                        c = mirror_min(t, m, tc, w)
                        if c is not None:
                            rows.append({"id": sid, "name": name, "ecl": ecl, "src": "tess", "sector": int(sec), "cycle": int(k),
                                         "t_min": c, "year": year(c), "oc_d": c - tc, "err_d": np.nan, "n": np.nan})
            if asas is not None and len(asas) > 50:
                c, e, nn = folded(asas.t.values, asas.mag.values, r, ph, w_cyc, rng)
                if c is not None:
                    rows.append({"id": sid, "name": name, "ecl": ecl, "src": "asas3", "sector": -1, "cycle": -1, "t_min": np.nan,
                                 "year": year(float(np.mean(asas.t.values))), "oc_d": c, "err_d": e, "n": nn})
        mm = pd.DataFrame([q for q in rows if q["id"] == sid])
        for ecl, _, _ in ecls:
            e = mm[(mm.ecl == ecl) & (mm.src == "tess")] if len(mm) else mm
            rec = {"id": sid, "name": name, "P": r.P, "ecl": ecl, "n_tess": len(e)}
            if len(e) >= 4 and np.ptp(e.year) > 1:
                cf, cov = np.polyfit(e.year, e.oc_d, 1, cov=True)
                res = e.oc_d - np.polyval(cf, e.year)
                rec.update(tess_slope_d_per_yr=cf[0], tess_slope_err=float(np.sqrt(cov[0, 0])), tess_rms_d=float(res.std()),
                           tess_oc_2022=float(np.polyval(cf, 2022.0)))
            aa = mm[(mm.ecl == ecl) & (mm.src == "asas3")] if len(mm) else mm
            if len(aa):
                rec.update(asas_year=float(aa.year.iloc[0]), asas_oc_d=float(aa.oc_d.iloc[0]), asas_err_d=float(aa.err_d.iloc[0]))
            summ.append(rec)
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        cols = {"p": "k", "p2": "tab:gray", "s": "tab:red", "s2": "tab:orange"}
        er = oc_era[oc_era.id == sid]
        er = er[np.isfinite(er.s) & ~er.era.str.startswith("T")]
        axs[0].errorbar(er.year, er.s * r.P, er.s_err * r.P, fmt="s", ms=4, color="tab:blue", label="primary, eras (eb_modern)")
        for ecl, _, _ in ecls:
            e = mm[mm.ecl == ecl] if len(mm) else mm
            if not len(e):
                continue
            te, aa = e[e.src == "tess"], e[e.src == "asas3"]
            for ax in axs:
                ax.plot(te.year, te.oc_d, ".", ms=3, color=cols[ecl], label=f"{ecl} TESS minima" if ax is axs[1] else None)
                if len(aa):
                    ax.errorbar(aa.year, aa.oc_d, aa.err_d, fmt="o", ms=5, mfc="none", color=cols[ecl],
                                label=f"{ecl} ASAS-3 folded" if ax is axs[1] else None)
        axs[0].set_title(f"{name}: century", fontsize=8)
        axs[1].set_xlim(2000, 2027)
        axs[1].set_title("2000 on (secondary O - C includes its fixed phase offset)", fontsize=8)
        for ax in axs:
            ax.set_xlabel("year", fontsize=7); ax.set_ylabel("O - C (d)", fontsize=7); ax.tick_params(labelsize=6)
            ax.axhline(0, lw=0.5, color="k")
        axs[0].legend(fontsize=6); axs[1].legend(fontsize=6, ncol=2)
        fig.suptitle(f"{name} ({sid})  P {r.P:.5f} d", fontsize=8)
        fig.tight_layout()
        fig.savefig(od / f"oc_{n}_{name.replace(' ', '_')}.png", dpi=110)
        plt.close(fig)
        s_ = pd.DataFrame([q for q in summ if q["id"] == sid])
        print(f"{name}: " + "  ".join(f"{q.ecl}: TESS {q.n_tess} minima, slope {getattr(q, 'tess_slope_d_per_yr', np.nan):+.4f}"
                                      f"±{getattr(q, 'tess_slope_err', np.nan):.4f} d/yr, rms {getattr(q, 'tess_rms_d', np.nan):.3f}"
                                      f"; ASAS-3 {getattr(q, 'asas_oc_d', np.nan):+.3f}±{getattr(q, 'asas_err_d', np.nan):.3f}"
                                      for q in s_.itertuples()), flush=True)
    pd.DataFrame(rows).to_csv(od / "minima.csv", index=False)
    pd.DataFrame(summ).to_csv(od / "summary.csv", index=False)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
