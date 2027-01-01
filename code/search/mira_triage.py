import argparse
import hashlib
import io
import pathlib
import sys
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from dasch_clean import clean, read_raw
from mira_lib import EPOCHS, JD_1900, MIN_BLOCK, epoch_period

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

HOME = pathlib.Path.home() / "r1-gaia-data"
DATA = HOME / "dasch"
ZTF_DIR = HOME / "ztf" / "lc"
RATIO_MIN, BOOT_MAX = 1.1, 0.01


BOOT = {"n_boot": 20, "spread": "sd"}


def eras(jd, mag, err, p_gaia, seed=SEED):
    rng = np.random.default_rng(seed)
    yr = 1900.0 + (jd - JD_1900) / 365.25
    out = {}
    for lab, a, b in EPOCHS:
        m = (yr >= a) & (yr < b)
        if m.sum() < MIN_BLOCK:
            out[lab] = None
            continue
        rule = BOOT["spread"]
        p, ratio, bsd, edge = epoch_period(jd[m], mag[m], err[m], p_gaia, rng, BOOT["n_boot"],
                                           "all" if rule == "q90" else rule)
        if isinstance(bsd, dict):
            bsd = bsd[rule]
        ok = (not edge) and ratio >= RATIO_MIN and bsd / p < BOOT_MAX
        out[lab] = (p, float(np.median(yr[m])), ok)
    if out["early"] and out["late"]:
        (pe, ye, oke), (pl, yl, okl) = out["early"], out["late"]
        return np.log(pl / pe) / (yl - ye), oke and okl
    return np.nan, False


def coords(sd):
    c = pd.read_csv(sd / "candidates_v3.csv", dtype={"id": str})
    c["id"] = c.id.str.strip()
    pos = pd.read_csv(DATA / "targets" / "tier_b_2026-12-02.csv", dtype={"id": str})
    c = c[c.tier.isin(["A", "B", "C"])].merge(pos[["id", "ra", "dec"]], on="id", how="left").sort_values("rank")
    cols = ["P_early", "Y_early", "P_late", "Y_late", "p_gaia", "rate_dd"]
    out = c[["rank", "id", "known", "tier"]].assign(ra=c.ra.round(7), dec=c.dec.round(7), **{k: c[k].round(6) for k in cols})
    out.to_csv(sd / "tierABC_coords.csv", index=False)
    print(f"{len(out)} stars -> {sd / 'tierABC_coords.csv'}")


def series_drops(args):
    sid, ref, pg, boot = args
    BOOT.update(boot)
    d = clean(read_raw(DATA / "lc" / f"{sid}.csv.gz"), ref)
    d = d[d.use & d.det]
    share = d.series.value_counts(normalize=True)
    drops = []
    for s in share[share >= 0.15].index:
        k = d[d.series != s]
        rd, ok = eras(k.jd.values, k.mag.values.astype(float), k.err.values.astype(float), pg)
        drops.append((s, round(float(share[s]), 3), rd, ok))
    return drops


def series_check(sd, workers=1):
    from concurrent.futures import ProcessPoolExecutor
    co = pd.read_csv(sd / "tierABC_coords.csv")
    st = pd.read_parquet(sd / "stars.parquet").set_index("id")
    jobs = [(r.id, float(st.loc[r.id, "ref_mag"]), float(st.loc[r.id, "p_gaia"]), dict(BOOT)) for r in co.itertuples()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            all_drops = list(ex.map(series_drops, jobs))
    else:
        all_drops = [series_drops(j) for j in jobs]
    rows = []
    for r, drops in zip(co.itertuples(), all_drops):
        fin = [(rd, ok) for _, _, rd, ok in drops if np.isfinite(rd)]
        same = bool(fin) and all(np.sign(rd) == np.sign(r.rate_dd) and abs(rd) >= 0.5 * abs(r.rate_dd) for rd, _ in fin)
        rows.append({"rank": r.rank, "id": r.id, "known": r.known, "tier": r.tier, "rate_dd": r.rate_dd,
                     "n_series_dropped": len(drops), "robust": same,
                     "n_sole": sum(1 for _, _, rd, _ in drops if not np.isfinite(rd)),
                     "min_ratio": min((rd / r.rate_dd for _, _, rd, ok in drops if np.isfinite(rd)), default=np.nan),
                     "drops": "; ".join(f"{s} ({sh:.0%}): " + (f"{rd:+.2e}{'' if ok else ' (below cuts)'}" if np.isfinite(rd) else "sole") for s, sh, rd, ok in drops)})
    out = pd.DataFrame(rows)
    out.to_csv(sd / "triage_series.csv", index=False)
    print(out[["rank", "id", "known", "tier", "rate_dd", "robust", "min_ratio", "drops"]].to_string(index=False))
    print("robust by tier:", out.groupby("tier").robust.agg(["sum", "size"]).to_dict("index"))


def ztf_fetch(sid, ra, dec):
    f = ZTF_DIR / f"{sid}.csv"
    if f.exists():
        return f.read_text()
    url = (f"https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE%20{ra:.6f}%20{dec:.6f}%200.0014"
           "&BANDNAME=g,r&FORMAT=csv")
    with urllib.request.urlopen(url, timeout=120) as resp:
        txt = resp.read().decode()
    ZTF_DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(txt)
    tmp.rename(f)
    time.sleep(1.0)
    return txt


def ztf_period(txt, p_gaia):
    d = pd.read_csv(io.StringIO(txt))
    if d.empty or "catflags" not in d:
        return np.nan, np.nan, 0, ""
    d = d[(d.catflags == 0) & d.mag.notna()]
    best = (np.nan, np.nan, 0, "")
    for band, g in d.groupby("filtercode"):
        if len(g) < 40:
            continue
        g = g.assign(m=g.mag - g.groupby("oid").mag.transform("median"))
        freq = np.linspace(1 / (1.25 * p_gaia), 1 / (0.75 * p_gaia), 5000)
        pw = LombScargle(g.mjd.values, g.m.values, g.magerr.values).power(freq)
        i = int(np.argmax(pw))
        if len(g) > best[2]:
            best = (float(1 / freq[i]), float(2000 + (g.mjd.median() - 51544.5) / 365.25), len(g), band)
    return best


def ztf_check(sd):
    co = pd.read_csv(sd / "tierABC_coords.csv")
    st = pd.read_parquet(sd / "stars.parquet").set_index("id")
    rows = []
    for r in co.itertuples():
        pg = float(st.loc[r.id, "p_gaia"])
        if r.dec < -31:
            rows.append({"rank": r.rank, "id": r.id, "P_ztf": np.nan, "Y_ztf": np.nan, "n_ztf": 0, "band": "",
                         "note": "south of ZTF"})
            continue
        try:
            p, y, n, band = ztf_period(ztf_fetch(r.id, r.ra, r.dec), pg)
            note = "" if n else "under 40 good points"
        except Exception as e:
            p, y, n, band, note = np.nan, np.nan, 0, "", f"error: {str(e)[:80]}"
        rows.append({"rank": r.rank, "id": r.id, "P_ztf": p, "Y_ztf": y, "n_ztf": n, "band": band, "note": note})
        print(r.rank, r.id, rows[-1], flush=True)
    z = pd.DataFrame(rows).merge(co[["rank", "known", "tier", "P_early", "P_late", "p_gaia", "rate_dd"]], on="rank")
    z["ztf_vs_gaia"] = z.P_ztf / z.p_gaia - 1
    z["ztf_continues"] = np.sign(z.P_ztf - z.P_late) == np.sign(z.rate_dd)
    z.to_csv(sd / "triage_ztf.csv", index=False)
    j = z[z.n_ztf > 0]
    print(f"\nZTF periods for {len(j)} of {len(z)}; |P_ztf/P_gaia - 1| median {j.ztf_vs_gaia.abs().median():.3f}")
    print(j[["rank", "id", "known", "tier", "P_early", "P_late", "p_gaia", "P_ztf", "n_ztf", "ztf_continues"]].round(1).to_string(index=False))


def sheets(sd):
    co = pd.read_csv(sd / "tierABC_coords.csv")
    st = pd.read_parquet(sd / "stars.parquet").set_index("id")
    bl = pd.read_parquet(sd / "blocks.parquet")
    z = pd.read_csv(sd / "triage_ztf.csv").set_index("rank") if (sd / "triage_ztf.csv").exists() else None
    od = sd / "sheets"
    od.mkdir(exist_ok=True)
    for k in range(0, len(co), 6):
        fig, axs = plt.subplots(2, 3, figsize=(11, 6))
        for ax, r in zip(axs.flat, co.iloc[k:k + 6].itertuples()):
            s = st.loc[r.id]
            b = bl[(bl.id == r.id) & (bl.kind == "over")]
            ax.plot(b.mid_year, b.period, "o-", ms=2, color="0.6", lw=0.8)
            for era, col in (("early", "C2"), ("late", "C3")):
                ax.errorbar(s[f"Y_{era}"], s[f"P_{era}"], yerr=s[f"boot_{era}"], fmt="D", color=col, ms=4)
            ax.errorbar(2017, s.p_gaia, yerr=s.p_gaia * s.gaia_rel_err, fmt="*", color="k", ms=8)
            if z is not None and r.rank in z.index and z.loc[r.rank, "n_ztf"] > 0:
                ax.plot(z.loc[r.rank, "Y_ztf"], z.loc[r.rank, "P_ztf"], "^", color="C4", ms=6)
            ax.set_title(f"#{r.rank} {r.tier} {r.known} {r.id[5:]}", fontsize=7)
            ax.tick_params(labelsize=6)
        for ax in axs.flat[len(co.iloc[k:k + 6]):]:
            ax.axis("off")
        fig.suptitle("grey: 20-yr blocks; green/red: pre-1953 / post-1968 (bootstrap SD); star: Gaia; triangle: ZTF",
                     fontsize=7)
        fig.tight_layout()
        fig.savefig(od / f"sheet_{k // 6 + 1}.png", dpi=110)
        plt.close(fig)
    print(f"-> {od}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["coords", "series", "ztf", "sheets"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--robust", action="store_true", help="series: era spread = 1.4826 MAD of 200 bootstrap periods")
    ap.add_argument("--spread", choices=["sd", "mad", "q90"], help="series: era spread rule over 200 bootstrap periods")
    ap.add_argument("--workers", type=int, default=1, help="series: processes")
    a = ap.parse_args()
    if a.robust:
        BOOT.update(n_boot=200, spread="mad")
    if a.spread:
        BOOT.update(n_boot=200, spread=a.spread)
    sd = DATA / "search" / f"mira_{a.tag}"
    out = {"coords": "tierABC_coords.csv", "series": "triage_series.csv", "ztf": "triage_ztf.csv"}.get(a.mode)
    if out and (sd / out).exists():
        sys.exit(f"{out} exists; outputs are never overwritten")
    if a.mode == "series":
        series_check(sd, a.workers)
    else:
        {"coords": coords, "ztf": ztf_check, "sheets": sheets}[a.mode](sd)


if __name__ == "__main__":
    main()
