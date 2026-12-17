import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eb_modern as em
from eb_timing import window, era_shift, CLIP
H = pathlib.Path.home() / "r1-gaia-data"
base = H / "dasch/search"
oc = pd.read_csv(base / "ebmodern_v2_2026-12-08/oc.csv")
st = pd.read_parquet(base / "ebtiming_v5_2026-12-08/stars.parquet").set_index("id")
sec = pd.read_parquet(H / "gaia_dr4/tier_a1_2026-12-02.parquet", columns=["SOURCE_ID", "derived_primary_ecl_phase", "derived_secondary_ecl_phase"])
sep = (sec.derived_secondary_ecl_phase - sec.derived_primary_ecl_phase) % 1.0
gap = pd.Series(np.minimum(sep, 1 - sep).values, index="gdr4_" + sec.SOURCE_ID.astype(str))

def mirror(x, m, dur, half):
    x = x - np.round(x)
    sel = np.abs(x) < half + dur
    x, m = x[sel], m[sel]
    if len(x) < 50:
        return np.nan
    o = np.argsort(x); x, m = x[o], m[o]
    nb = 400
    edges = np.linspace(x.min(), x.max(), nb + 1)
    k = np.digitize(x, edges) - 1
    bx = np.array([x[k == i].mean() if (k == i).any() else np.nan for i in range(nb)])
    bm = np.array([np.median(m[k == i]) if (k == i).any() else np.nan for i in range(nb)])
    g = np.isfinite(bx); bx, bm = bx[g], bm[g]
    best, bs = np.inf, np.nan
    for s in np.arange(-half + dur, half - dur, dur / 200):
        u = np.linspace(0.02 * dur, 1.0 * dur, 60)
        a = np.interp(s + u, bx, bm, left=np.nan, right=np.nan)
        b = np.interp(s - u, bx, bm, left=np.nan, right=np.nan)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 40:
            continue
        v = np.mean((a[ok] - b[ok]) ** 2)
        if v < best:
            best, bs = v, s
    return bs

CUT = 1.2
for sid in oc.id.unique():
    r = st.loc[sid]
    half = window(r.dur, gap.get(sid, np.nan))
    d = em.tess(sid, r.ra, r.dec)
    if d is None:
        continue
    rng = np.random.default_rng(1)
    v2 = oc[(oc.id == sid) & oc.era.str.startswith("T")].set_index("era")
    print(f"{sid} P {r.P:.3f} dur {r.dur * r.P:.3f} d  depth_gaia {r.depth_gaia:.2f}")
    for s_, ds in d.groupby("sector"):
        x = (ds.t.values - r.T0) / r.P - r.phi_e
        m = ds.mag.values - np.median(ds.mag.values)
        nf = int((m > CUT).sum())
        keep = m <= CUT
        rec = era_shift(x[keep], np.clip(m[keep], *CLIP), "m", r.dur, half, 20, 4.0, rng)
        mc = mirror(x, m, r.dur, half)
        old = v2.s.get(f"T{s_}", np.nan)
        print(f"  T{s_:>3} {2010 + ds.t.mean() / 365.25:.1f}  v2 {old * r.P:+.3f}  cut {rec['s'] * r.P:+.3f}±{rec['s_err'] * r.P:.3f} (dropped {nf})  mirror {mc * r.P:+.3f}")
