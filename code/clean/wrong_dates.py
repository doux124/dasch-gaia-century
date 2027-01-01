import argparse
import hashlib
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from dasch_clean import clean, read_raw

HOME = pathlib.Path.home() / "r1-gaia-data"
REL = HOME / "paper" / "release_v7_2026-12-17"
SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)
FAINT = 0.75
MARGIN = 0.5


def one(job):
    group, sid, ref, eph, bad = job
    c = clean(read_raw(HOME / "dasch" / "lc" / f"{sid}.csv.gz"), ref)
    wrong = np.array([(str(s).lower(), int(p)) in bad for s, p in zip(c.series, c.plate)], dtype=bool)
    det = c.use & c.det
    out = {"group": group, "id": sid, "detections": int(det.sum()), "detections_wrong_date": int((det & wrong).sum())}
    if eph is not None:
        period, tmin, width = eph
        phase = ((c.jd - tmin) / period + 0.5) % 1 - 0.5
        covered = c.use & (c.lim.to_numpy(float) >= ref + MARGIN)
        faint = covered & (~c.det | (c.mag > ref + FAINT)) & (phase.abs() <= width / 2)
        out.update(faint_in_eclipse=int(faint.sum()), faint_in_eclipse_wrong_date=int((faint & wrong).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list", help="CSV of plates with wrong dates (columns series, plate)")
    ap.add_argument("--n-controls", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    b = pd.read_csv(a.list)
    bad = set(zip(b.series.str.lower(), b.plate.astype(int)))
    sm = pd.concat([pd.read_parquet(f, columns=["id", "ref_mag", "n_det", "n_decades5"])
                    for f in sorted((HOME / "dasch" / "clean").glob("summary_v1_*.parquet"))]).drop_duplicates("id").set_index("id")
    jobs = []
    for group, stem in (("binaries", "eb_century_ephemerides"), ("miras", "mira_period_changes"), ("fades", "single_fades")):
        t = pd.read_csv(REL / f"{stem}.csv")
        for r in t.itertuples():
            sid = f"gdr4_{r.gaia_dr4_source_id}"
            eph = (r.p_century_d, r.tmin_hjd_bjd, r.eclipse_width_phase) if group == "binaries" else None
            jobs.append((group, sid, float(sm.ref_mag[sid]), eph, bad))
    usable = sm[(sm.n_det >= 50) & (sm.n_decades5 >= 4)].index
    ctl = pd.read_csv(HOME / "dasch" / "targets" / "tier_d_2026-12-04.csv", dtype=str)["id"]
    ctl = [i for i in ctl if i in usable]
    for sid in np.random.default_rng(SEED).choice(ctl, a.n_controls, replace=False):
        jobs.append(("controls", sid, float(sm.ref_mag[sid]), None, bad))
    with ProcessPoolExecutor(a.workers) as ex:
        d = pd.DataFrame(list(ex.map(one, jobs, chunksize=10)))
    s = d.groupby("group").sum(numeric_only=True)
    s["percent_detections_wrong_date"] = 100 * s.detections_wrong_date / s.detections
    (HOME / "dasch" / "clean" / "wrong_dates_v1.json").write_text(json.dumps(s.to_dict("index"), indent=1))
    print(s.T.round(3).to_string())


if __name__ == "__main__":
    main()
