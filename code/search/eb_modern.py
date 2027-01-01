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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eb_timing import CLIP, era_shift, fit, gaia_index, load_gaia, window

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

HOME = pathlib.Path.home() / "r1-gaia-data"
MOD = HOME / "modern"
V3_CANDS = ["gdr4_6000420920026118656", "gdr4_1749263080705568256", "gdr4_3341729128905719808", "gdr4_4152477667146405632",
         "gdr4_5941742320941809536", "gdr4_5982256472571455360", "gdr4_5302898955336917120", "gdr4_5531621116483565312",
         "gdr4_6748088826900811904"]
V3_NAMES = ["EV Lup", "ASAS J204142+0810.3", "DN Ori", "W Sct", "ASAS J161921-4803.2", "LV Nor", "QQ Car", "OQ Pup",
         "ASAS J195222-3233.7"]
SETS = {"asas3": (5, 4.0), "ztf": (5, 4.0), "tess": (20, 4.0)}


def get(url, f, timeout=120):
    if f.exists():
        return f.read_bytes()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        b = r.read()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(f.suffix + ".part").write_bytes(b)
    f.with_suffix(f.suffix + ".part").rename(f)
    time.sleep(1.0)
    return b


def asas_id(ra, dec):
    h = ra / 15.0
    hh, mm = int(h), int((h % 1) * 60)
    ss = int(round(((h % 1) * 60 % 1) * 60, 6))
    s = "-" if dec < 0 else "+"
    d = abs(dec)
    dd, dm = int(d), (d % 1) * 60
    return f"{hh:02d}{mm:02d}{ss:02d}{s}{dd:02d}{int(dm):02d}.{int((dm % 1) * 10)}"


def asas3(sid, ra, dec):
    for k, (dra, ddec) in enumerate([(0, 0), (0, 1 / 600), (0, -1 / 600), (1 / 240, 0), (-1 / 240, 0)]):
        txt = get(f"http://www.astrouw.edu.pl/cgi-asas/asas_cgi_get_data?{asas_id(ra + dra, dec + ddec)},asas3",
                  MOD / "asas3" / f"{sid}_{k}.txt").decode(errors="replace")
        d = parse_asas(txt, ra, dec)
        if d is not None:
            return d
    return None


def parse_asas(txt, ra, dec):
    out, cur, keep, r = [], [], False, np.nan
    for line in txt.splitlines() + ["#dataset= end"]:
        if line.startswith("#dataset="):
            if keep and cur:
                d = pd.DataFrame(cur, columns=["hjd", "mag", "grade"])
                d = d[d.grade.isin(["A", "B"]) & (d.mag < 29)]
                if len(d):
                    out.append(d.assign(mag=d.mag - d.mag.median()))
            cur, keep = [], False
        elif line.startswith("#ra="):
            r = float(line.split()[1]) * 15.0
        elif line.startswith("#dec="):
            de = float(line.split()[1])
            keep = np.hypot((r - ra) * np.cos(np.radians(dec)), de - dec) * 3600 <= 30
        elif line.strip() and not line.startswith("#"):
            p = line.split()
            cur.append((float(p[0]) + 2450000.0, float(p[1]), p[11]))
    if not out:
        return None
    d = pd.concat(out)
    return pd.DataFrame({"t": d.hjd.values - 2455197.5, "mag": d.mag.values})


def ztf(sid, ra, dec):
    if dec < -31:
        return None
    url = (f"https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE%20{ra:.6f}%20{dec:.6f}%200.0014"
           "&BANDNAME=g,r&FORMAT=csv")
    d = pd.read_csv(io.BytesIO(get(url, MOD / "ztf" / f"{sid}.csv")))
    if d.empty or "catflags" not in d:
        return None
    d = d[(d.catflags == 0) & d.mag.notna()]
    d = d.assign(m=d.mag - d.groupby("oid").mag.transform("median"))
    return pd.DataFrame({"t": d.mjd.values - 55197.0, "mag": d.m.values}) if len(d) else None


def tess_files(cache, ra, dec):
    from astropy.io import fits
    files = sorted(cache.glob("*.fits"))
    tic = {}
    for f in files:
        h0 = fits.getheader(f, 0)
        tic[f] = (h0.get("TICID"), np.hypot((h0.get("RA_OBJ", np.nan) - ra) * np.cos(np.radians(dec)), h0.get("DEC_OBJ", np.nan) - dec))
    if not tic:
        return files
    best = min(tic.values(), key=lambda v: v[1] if np.isfinite(v[1]) else np.inf)[0]
    return [f for f in files if tic[f][0] == best]


def tess(sid, ra, dec):
    from astropy.io import fits
    from astroquery.mast import Observations
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    cache = MOD / "tess" / sid
    if not cache.exists():
        obs = Observations.query_criteria(coordinates=SkyCoord(ra, dec, unit="deg"), radius=0.003 * u.deg,
                                          dataproduct_type="timeseries", obs_collection="HLSP", provenance_name="QLP")
        cache.mkdir(parents=True)
        for r in obs:
            url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={r['dataURL']}"
            get(url, cache / str(r["dataURL"]).rsplit("/", 1)[1], timeout=300)
    parts = []
    for f in tess_files(cache, ra, dec):
        with fits.open(f) as h:
            d = h[1].data
            t, fl, q = np.asarray(d["TIME"], float), np.asarray(d["SAP_FLUX"], float), np.asarray(d["QUALITY"])
        m = np.isfinite(t) & np.isfinite(fl) & (fl > 0) & (q == 0)
        if m.sum() < 50:
            continue
        sec = int(str(f.name).split("_s0")[1][:3]) if "_s0" in f.name else -1
        parts.append(pd.DataFrame({"t": t[m] + 2457000.0 - 2455197.5, "mag": -2.5 * np.log10(fl[m] / np.median(fl[m])),
                                   "sector": sec}))
    return pd.concat(parts, ignore_index=True) if parts else None


def time_set(d, r, half, kind, rng):
    if d is None or len(d) < 30:
        return None
    x = (d.t.values - r.T0) / r.P - r.phi_e
    mi, zm = SETS[kind]
    rec = era_shift(x, np.clip(d.mag.values - np.median(d.mag.values), *CLIP), "m", r.dur, half, mi, zm, rng)
    return {"era": kind, "E": float(np.mean(x)), "year": float(2010.0 + np.mean(d.t.values) / 365.25), **rec}


def plot(r, name, oc, rank, od, data):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    ok = oc[np.isfinite(oc.s)]
    axs[0].errorbar(ok.year, ok.s * r.P, yerr=ok.s_err * r.P, fmt="o", color="k", ms=4)
    for _, q in ok.iterrows():
        axs[0].annotate(q.era, (q.year, q.s * r.P), fontsize=7, xytext=(4, 4), textcoords="offset points")
    axs[0].axhline(0, color="0.6", lw=0.6)
    axs[0].set_xlabel("year", fontsize=7)
    axs[0].set_ylabel("O - C (days)", fontsize=7)
    for (k, d), col in zip(data.items(), ("C0", "C2", "C3", "C1")):
        if d is None:
            continue
        x = (d.t.values - r.T0) / r.P - r.phi_e
        ph = (x - np.rint(x)) / r.dur
        m = np.abs(ph) < 3
        axs[1].plot(ph[m], d.mag.values[m] - np.median(d.mag.values), ".", ms=2, color=col, label=k, alpha=0.6)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("phase from predicted eclipse (eclipse widths)", fontsize=7)
    axs[1].legend(fontsize=6)
    for ax in axs:
        ax.tick_params(labelsize=7)
    fig.suptitle(f"#{rank} {name} ({r.id})  P {r.P:.5f} d", fontsize=8)
    fig.tight_layout()
    fig.savefig(od / f"oc_{rank}_{r.id}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="ebtiming_v5_2026-12-08")
    ap.add_argument("--ids", default="", help="comma-separated ids instead of the base run's candidates")
    a = ap.parse_args()
    od = HOME / "dasch" / "search" / f"ebmodern_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    base = HOME / "dasch" / "search" / a.base
    st = pd.read_parquet(base / "stars.parquet").set_index("id")
    er = pd.read_parquet(base / "eras.parquet")
    if a.ids:
        cands = a.ids.split(",")
    else:
        f_ = st[st.dchi2.notna()]
        cands = list(f_[f_["pass"] | (f_.robust & (f_.dchi2 >= 8))].sort_values("dchi2", ascending=False).index)
    names = dict(zip(V3_CANDS, V3_NAMES))
    sec = pd.read_parquet(HOME / "gaia_dr4" / "tier_a1_2026-12-02.parquet",
                          columns=["SOURCE_ID", "derived_primary_ecl_phase", "derived_secondary_ecl_phase"])
    sep = (sec.derived_secondary_ecl_phase - sec.derived_primary_ecl_phase) % 1.0
    gap = pd.Series(np.minimum(sep, 1 - sep).values, index="gdr4_" + sec.SOURCE_ID.astype(str))
    od.mkdir(parents=True)
    rows, fits_ = [], []
    for rank, sid in enumerate(cands, 1):
        name = names.get(sid, sid)
        r = st.loc[sid].copy()
        r["id"] = sid
        half = window(r.dur, gap.get(sid, np.nan))
        rng = np.random.default_rng(SEED + int(sid[5:]))
        data = {}
        for k, fn in (("asas3", asas3), ("ztf", ztf), ("tess", tess)):
            try:
                data[k] = fn(sid, r.ra, r.dec)
            except Exception as e:
                print(f"  {name} {k}: {str(e)[:120]}", flush=True)
                data[k] = None
        eras = er[er.id == sid][["era", "E", "year", "s", "s_err", "z", "n_in", "n_rows", "edge"]].to_dict("records")
        for k, d in data.items():
            if k == "tess" and d is not None:
                for sec, ds in d.groupby("sector"):
                    rec = time_set(ds, r, half, "tess", rng)
                    if rec:
                        eras.append({**rec, "era": f"T{sec}"})
                continue
            rec = time_set(d, r, half, k, rng)
            if rec:
                eras.append(rec)
        oc = pd.DataFrame(eras).assign(id=sid, name=name, P=r.P, dur=r.dur)
        rows.append(oc)
        f_old = fit([e for e in eras if e["era"] in ("A", "B", "C", "G")], r.P)
        f_all = fit(eras, r.P)
        fits_.append({"rank": rank, "id": sid, "name": name, "P": r.P, **{f"base_{k}": v for k, v in f_old.items()},
                      **{f"all_{k}": v for k, v in f_all.items()}})
        show = oc[["era", "year", "s", "s_err", "z", "n_in"]].assign(oc_d=oc.s * r.P, err_d=oc.s_err * r.P)
        print(f"#{rank} {name}: " + "  ".join(f"{q.era} {q.year:.0f} {q.oc_d:+.3f}±{q.err_d:.3f}" for q in show.itertuples()
                                             if np.isfinite(q.s)) + f"  | dchi2 base {f_old['dchi2']:.1f} -> all {f_all['dchi2']:.1f}",
              flush=True)
        plot(r, name, oc, rank, od, {"Gaia": load_gaia(gaia_index(), int(sid[5:])).rename(columns={"g_obs_time": "t", "g_mag": "mag"}), **data})
    pd.concat(rows).to_csv(od / "oc.csv", index=False)
    pd.DataFrame(fits_).round(8).to_csv(od / "fits.csv", index=False)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
