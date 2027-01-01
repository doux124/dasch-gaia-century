import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clean"))
from injection import inject_box, load_control
from single_event_v2 import COVER, FADE

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
DT = 2.0 / 365.25


def screen(c, ref, cen, dur):
    w = c[np.abs(c.year.values - cen) <= dur / 2]
    cov = w.use.values & (w.lim.values >= ref + COVER)
    faint = cov & ((~w.det.values) | (w.mag.values > ref + FADE))
    normal = w.use.values & w.det.values & (w.mag.values <= ref + FADE)
    fy, ny = np.sort(w.year.values[faint]), np.sort(w.year.values[normal])
    if len(fy) == 0:
        return np.nan, np.nan, 0
    if len(ny):
        i = np.searchsorted(ny, fy)
        d = np.minimum(np.abs(fy - ny[np.clip(i - 1, 0, len(ny) - 1)]), np.abs(fy - ny[np.clip(i, 0, len(ny) - 1)]))
        contra = float((d <= DT).mean())
    else:
        contra = 0.0
    fdet = float((w.det.values[faint]).mean())
    return contra, fdet, int(faint.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-inj", type=int, default=400)
    a = ap.parse_args()
    sd = DATA / "search" / f"a2_{a.tag}"
    if (sd / "screen.csv").exists():
        sys.exit("screen.csv exists; outputs are never overwritten")
    rep_null = json.loads((DATA / "clean" / "se2_v3x_2026-12-05" / "report.json").read_text())["v1"]["two_series"]
    thr = float(rep_null["thr_far_1pct"])

    nd = pd.read_parquet(DATA / "clean" / "se2_v3x_2026-12-05" / "null.parquet")
    fa = nd[(nd.model == "v1") & (nd.z >= thr) & (nd.n_series >= 2)].copy()
    out = []
    for r in fa.itertuples():
        c, ref = load_control(r.id)
        out.append((r.id, r.z, r.centre, r.dur, *screen(c, ref, r.centre, r.dur)))
    fa = pd.DataFrame(out, columns=["id", "z", "cen", "dur", "contra", "faint_det", "n_faint"])
    fa.round(4).to_csv(sd / "screen_null.csv", index=False)

    inj = pd.read_parquet(DATA / "clean" / "se2_v3x_2026-12-05" / "inj.parquet")
    inj = inj[(inj.model == "v1") & (inj.depth >= 1.0) & (inj.z >= thr) & (inj.n_series >= 2)
              & (np.abs(inj.cen - inj.cen_inj) <= (inj.dur_inj + inj.dur) / 2)]
    inj = inj.sample(min(a.n_inj, len(inj)), random_state=SEED)
    io = []
    for r in inj.itertuples():
        c, ref = load_control(r.id)
        ci = inject_box(c, np.abs(c.year.values - r.cen_inj) <= r.dur_inj / 2, r.depth)
        io.append((r.id, r.depth, r.dur_inj, *screen(ci, ref, r.cen, r.dur)))
    io = pd.DataFrame(io, columns=["id", "depth", "dur_inj", "contra", "faint_det", "n_faint"])

    st = pd.read_parquet(sd / "stars.parquet")
    wn = pd.read_parquet(sd / "windows.parquet")
    wn = wn.merge(st[["id", "median_mag_g_fov", "depth_g", "is_yso", "ra", "dec", "pass"]], on="id")
    rows = []
    for r in wn.itertuples():
        c, ref = load_control(r.id)
        rows.append((*screen(c, ref, r.cen, r.dur),))
    wn[["contra", "faint_det", "n_faint"]] = pd.DataFrame(rows, index=wn.index)
    wn = wn.sort_values(["id", "z"], ascending=[True, False])
    wn["best"] = ~wn.duplicated("id")

    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    rep = {"threshold_z": thr, "n_null_false_alarms": len(fa),
           "null_contra_quantiles": fa.contra.quantile(qs).round(3).to_dict(),
           "inj_contra_quantiles": io.contra.quantile(qs).round(3).to_dict(),
           "null_faint_det_quantiles": fa.faint_det.quantile(qs).round(3).to_dict(),
           "inj_faint_det_quantiles": io.faint_det.quantile(qs).round(3).to_dict()}
    for cut in (0.05, 0.1, 0.15, 0.2, 0.3):
        rep[f"cut_{cut}"] = {"null_kept": int((fa.contra <= cut).sum()), "inj_kept_frac": round(float((io.contra <= cut).mean()), 3),
                             "a2_best_kept": int(((wn.contra <= cut) & wn.best & wn["pass"]).sum())}
    with open(sd / "screen.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    wn.round(4).to_csv(sd / "screen.csv", index=False)
    print(json.dumps(rep, indent=1, default=float))
    print(fa.sort_values("contra").round(3).to_string(index=False))
    print(wn[wn.best].sort_values("contra")[["id", "z", "cen", "dur", "n_in", "k", "n_series", "contra", "faint_det",
                                             "n_faint", "median_mag_g_fov", "depth_g", "is_yso"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
