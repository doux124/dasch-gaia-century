import argparse
import glob
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
LC_DIR, STATUS_DIR, OUT_DIR = DATA / "lc", DATA / "status", DATA / "clean"

COLS = {"date_jd": "jd", "series": "series", "plate_number": "plate", "mosaic_number": "mos",
        "solution_number": "sol", "exposure_number": "exp", "limiting_mag_local": "lim", "ref_number": "ref",
        "magcal_magdep": "mag", "magcal_magdep_rms": "cal_rms", "magcal_local_error": "err", "aflags": "aflags",
        "bflags": "bflags", "reject_flag": "bin_reject", "plate_center_dist_deg": "center_dist",
        "blended_mag": "blended_mag", "mask_index": "mask_index"}

A_BAD = sum(1 << b for b in (6, 7, 8, 10, 11, 12, 15, 21, 22, 24, 25, 27, 29))
A_SOFT = sum(1 << b for b in (14, 20, 23, 26, 28, 30))
MAX_ERR = 0.6
A_NEAR_LIM, A_CAT_UNCERTAIN = 1 << 13, 1 << 19
B_BAD = sum(1 << b for b in (2, 3, 4, 5, 6, 7, 10, 20, 29))
A_NAMES = {6: "high_background", 7: "bad_plate", 8: "multexp_unmatched", 10: "multexp_blend", 11: "large_iso_rms",
           12: "large_local_rms", 15: "drad_unknown", 21: "blend_c", 22: "blend_bc", 24: "pickering_wedge",
           25: "suspected_defect", 27: "rejected_blend", 29: "too_bright"}
INFORMATIVE_MARGIN = 0.5
JD_1900 = 2415020.5


def read_raw(path):
    d = pd.read_csv(path, usecols=list(COLS), dtype={"series": str, "ref_number": "Int64"})
    d = d.rename(columns=COLS)
    d = d[~(d["sol"].fillna(0) >= 1)].reset_index(drop=True)
    d["det"] = d["ref"].notna() & d["mag"].notna()
    d["year"] = 1900.0 + (d["jd"] - JD_1900) / 365.25
    return d


def clean(d, ref_mag):
    d = d.copy()
    why = pd.Series("", index=d.index, dtype=object)
    det = d["det"].to_numpy()
    af = d["aflags"].fillna(0).astype(np.int64).to_numpy()
    bf = d["bflags"].fillna(0).astype(np.int64).to_numpy()
    for bit, name in A_NAMES.items():
        hit = det & ((af >> bit) & 1).astype(bool) & (why == "").to_numpy()
        why[hit] = name
    why[det & (bf & B_BAD).astype(bool) & (why == "").to_numpy()] = "bflags"
    why[det & (d["bin_reject"].fillna(0).to_numpy() != 0) & (why == "").to_numpy()] = "local_bin_reject"
    err = d["err"].to_numpy(dtype=float)
    why[det & ~(err <= MAX_ERR) & (why == "").to_numpy()] = "large_error"
    lim = d["lim"].to_numpy(dtype=float)
    why[~det & ~((lim > 8) & (lim < 19))] = "bad_limit"
    d["why"] = why
    d["use"] = why == ""
    d["near_lim"] = det & ((af & A_NEAR_LIM) != 0)
    d["strict"] = d["use"] & ((af & A_SOFT) == 0)
    d["informative"] = ~det & d["use"] & (lim >= ref_mag + INFORMATIVE_MARGIN)
    d["_pri"] = np.select([d["use"] & d["det"], d["use"]], [0, 1], 2)
    d = d.sort_values(["series", "plate", "exp", "_pri"]).drop_duplicates(["series", "plate", "exp"])
    return d.drop(columns="_pri").sort_values("jd").reset_index(drop=True)


def stdmags():
    out = {}
    for f in STATUS_DIR.glob("*.csv"):
        s = pd.read_csv(f, usecols=["id", "status", "stdmag"])
        s = s[s.status == "ok"]
        out.update(zip(s["id"], s["stdmag"]))
    return out


def summarise(args):
    path, apass_b = args
    sid = pathlib.Path(path).name.removesuffix(".csv.gz")
    try:
        d = read_raw(path)
    except Exception as e:
        return {"id": sid, "error": str(e)[:200]}, {}
    det_ok = d["det"]
    c0 = clean(d, apass_b if np.isfinite(apass_b) else 99.0)
    good = c0[c0.use & c0.det & ~c0.near_lim]
    ref, ref_src = apass_b, "apass"
    if len(good) >= 20 and (not np.isfinite(apass_b) or abs(good.mag.median() - apass_b) > 1.0):
        ref, ref_src = float(good.mag.median()), "plates"
        c0 = clean(d, ref)
        good = c0[c0.use & c0.det & ~c0.near_lim]
    kd = c0[c0.use & c0.det]
    yrs = kd["year"].to_numpy()
    dec = np.floor(yrs / 10).astype(int)
    row = {"id": sid, "n_rows": len(d), "n_raw_det": int(det_ok.sum()), "n_exposures": len(c0),
           "n_det": len(kd), "n_det_strict": int((c0.strict & c0.det).sum()), "n_det_good": len(good), "n_ul": int((c0.use & ~c0.det).sum()),
           "n_ul_inform": int(c0.informative.sum()),
           "ref_mag": ref, "ref_src": ref_src, "apass_b": apass_b,
           "med_mag": float(good.mag.median()) if len(good) else np.nan,
           "rms_mag": float(1.4826 * (good.mag - good.mag.median()).abs().median()) if len(good) > 2 else np.nan,
           "year_min": float(yrs.min()) if len(yrs) else np.nan, "year_max": float(yrs.max()) if len(yrs) else np.nan,
           "n_decades5": int((np.bincount(dec - dec.min()) >= 5).sum()) if len(dec) else 0,
           "error": ""}
    whys = c0.loc[c0.why != "", "why"].value_counts().to_dict()
    return row, whys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["summary"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--list", help="only the stars in this fetch_queue list CSV (column id)")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"summary_{a.tag}.parquet"
    if out.exists():
        sys.exit(f"{out} exists; outputs are never overwritten")
    sm = stdmags()
    files = sorted(glob.glob(str(LC_DIR / "*.csv.gz")))
    if a.list:
        want = set(pd.read_csv(a.list, usecols=["id"])["id"])
        files = [f for f in files if pathlib.Path(f).name.removesuffix(".csv.gz") in want]
    if a.limit:
        files = files[: a.limit]
    jobs = [(f, float(sm.get(pathlib.Path(f).name.removesuffix(".csv.gz"), np.nan))) for f in files]
    rows, whys = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (row, w) in enumerate(ex.map(summarise, jobs, chunksize=50)):
            rows.append(row)
            for k, v in w.items():
                whys[k] = whys.get(k, 0) + v
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    s = pd.DataFrame(rows)
    s.to_parquet(out, index=False)
    print(f"{len(s):,} stars -> {out}")
    tot_det = s.n_raw_det.sum()
    print(f"raw detections {tot_det:,}; per exposure kept {s.n_det.sum():,}; rejected by reason:")
    for k, v in sorted(whys.items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s} {v:>10,}")


if __name__ == "__main__":
    main()
