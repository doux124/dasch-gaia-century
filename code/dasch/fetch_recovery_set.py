import pathlib
import sys
import time

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

import daschlab

SESS = pathlib.Path.home() / "r1-gaia-data" / "dasch_sessions"


def fetch(name):
    t0 = time.time()
    c = SkyCoord.from_name(name)
    sess = daschlab.open_session(root=str(SESS / daschlab.source_name_to_fs_name(name)), interactive=False)
    sess.select_target(coords=c)
    sess.select_refcat("apass")
    rc = sess.refcat()
    sep = rc["pos"].separation(c).to(u.arcsec)
    i = int(np.argmin(sep))
    lc = sess.lightcurve(i)
    m = lc["magcal_magdep"]
    det = ~np.ma.getmaskarray(m) & np.isfinite(np.ma.filled(m.astype(float), np.nan))
    yr = lc["time"].jyear
    print(f"{name}: APASS {rc['ref_text'][i]} at {sep[i]:.1f}, stdmag {float(rc['stdmag'][i]):.2f}; "
          f"{det.sum()} detections + {(~det).sum()} upper limits, {yr.min():.0f} to {yr.max():.0f}, "
          f"detected mag {np.nanmin(np.ma.filled(m.astype(float), np.nan)):.2f} to "
          f"{np.nanmax(np.ma.filled(m.astype(float), np.nan)):.2f} ({time.time() - t0:.0f} s)", flush=True)
    return lc


if __name__ == "__main__":
    for n in sys.argv[1:]:
        try:
            fetch(n)
        except Exception as e:
            print(f"{n}: FAILED {str(e)[:300]}", flush=True)
