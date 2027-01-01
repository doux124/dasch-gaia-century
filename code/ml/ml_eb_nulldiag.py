import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import ml_common as mc
from ml_eb import derive, load_rows, star_arrays

TB, TM = mc.base_thr()["bp"], mc.base_thr()["mp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--plate-tag", default="v2")
    ap.add_argument("--masked", default="", help="masknull tag: use its scans and masks for the nulls")
    ap.add_argument("--out", default="nulldiag_v1")
    a = ap.parse_args()
    od = mc.ML / f"eb_{a.tag}"
    oo = od / a.out
    if oo.exists():
        sys.exit(f"{oo} exists")
    t = pd.read_parquet(od / "tasks.parquet")
    s = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("scan_*.parquet"))])
    d = t.merge(s, on="task")
    d = d[d.error.fillna("") == ""]
    fp = lambda x: ((x.z_mp >= TM) & (x.ns_mp >= 2)) | ((x.z_bp >= TB) & (x.ns_bp >= 2))
    tg = d[d.set == "target"].copy()
    tg["tp"] = fp(tg)
    tg["dtg"] = np.where(tg.z_bp / TB >= tg.z_mp / TM, tg.d_bp, tg.d_mp)
    if a.masked:
        from ml_eb_masknull import KEYS, mask_rows, tracks_table
        mk = pd.concat([pd.read_parquet(f) for f in sorted((od / f"masknull_{a.masked}").glob("part_*.parquet"))])
        mk = mk[mk.error.fillna("") == ""]
        tracks = tracks_table(t, s[s.error.fillna("") == ""])
        d = pd.concat([d[d.set != "target_null_r"], t.merge(mk, on="task")[lambda x: x.set == "target_null_r"]])
    n = d[d.set == "target_null_r"].merge(tg[["id", "tp", "dtg", "phi_e"]].rename(columns={"phi_e": "phi_t"}), on="id")
    n = n[n.tp].copy()
    n["fa"] = fp(n)
    n["use_b"] = n.z_bp / TB >= n.z_mp / TM
    stars = pd.read_parquet(mc.ML / "rows_v1" / "stars.parquet")
    ref = dict(zip(stars.sid, stars.ref))
    rows = load_rows(n.sid.unique(), "v1", a.plate_tag)
    out = []
    for _, r in n.iterrows():
        g = rows.get(int(r.sid))
        if g is None:
            continue
        S = star_arrays(g, ref[int(r.sid)])
        D_t = r.T0 - S["t"].min()
        if a.masked and tracks.get(r.src) is not None:
            mm = mask_rows(S["t"], tracks[r.src])
            S = {k: (S[k][~mm] if k in KEYS else S[k]) for k in S}
            g = g[~mm].reset_index(drop=True)
        cov, faint, det, rr, sig, e = derive(S)
        tt = S["t"]
        D = r.T0 - tt.min()
        dl = r.d_bp if r.use_b else r.d_mp
        fq_n = 1.0 / r.P0 + dl / D
        x = fq_n * (tt - r.T0) - r.phi_e
        inw = np.abs(x - np.rint(x)) < r.dur / 2
        fq_t = 1.0 / r.P0 + r.dtg / D_t
        xt = fq_t * (tt - r.T0) - r.phi_t
        ph = (xt - np.rint(xt)) / r.dur
        m = inw & (cov | det)
        yr = 2010.0 + (g.jd.values[m] - mc.JD_GAIA) / 365.25
        out.append(pd.DataFrame({"task": r.task, "id": r.id, "fa": r.fa, "use_b": r.use_b, "year": yr,
                                 "series": S["ser"][m], "cov": cov[m], "det": det[m], "faint": faint[m],
                                 "p": S["p"][m], "off": rr[m], "e": e[m], "sig": sig[m], "v": e[m] / sig[m] / r.kappa, "ph_widths": ph[m]}))
    oo.mkdir()
    pl = pd.concat(out, ignore_index=True)
    pl.to_csv(oo / "plates.csv", index=False)
    n.to_csv(oo / "tasks.csv", index=False)
    print(f"{len(n)} null tasks, {len(pl)} in-window plates -> {oo}")


if __name__ == "__main__":
    main()
