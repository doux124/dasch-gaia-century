import io
import pathlib
import time

import numpy as np
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad

import daschlab

DATA = pathlib.Path.home() / "r1-gaia-data"
SESS = DATA / "dasch_sessions"
SESS.mkdir(parents=True, exist_ok=True)


def simbad_coords(name):
    t0 = time.time()
    c = SkyCoord.from_name(name)
    print(f"SIMBAD {name}: {c.to_string('hmsdms')} ({time.time() - t0:.1f} s)")
    return c


def dasch_lightcurve(name, coords):
    t0 = time.time()
    sess = daschlab.open_session(root=str(SESS / daschlab.source_name_to_fs_name(name)), interactive=False)
    sess.select_target(coords=coords)
    sess.select_refcat("apass")
    rc = sess.refcat()
    sep = rc["pos"].separation(coords).to(u.arcsec)
    i = int(np.argmin(sep))
    print(f"DASCH refcat: {len(rc)} sources in field; nearest at {sep[i]:.1f}, "
          f"refcat mag {rc['stdmag'][i]} ({time.time() - t0:.1f} s)")
    t1 = time.time()
    lc = sess.lightcurve(i)
    det = lc.match_detected() if hasattr(lc, "match_detected") else lc
    years = det["time"].jyear
    print(f"DASCH light curve: {len(lc)} rows, {len(det)} detections, "
          f"{years.min():.1f} to {years.max():.1f} ({time.time() - t1:.1f} s)")
    return lc


def ztf_lightcurve(coords):
    t0 = time.time()
    url = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
    pos = f"CIRCLE {coords.ra.deg:.6f} {coords.dec.deg:.6f} 0.00056"
    r = requests.get(url, params={"POS": pos, "FORMAT": "csv"}, timeout=120)
    r.raise_for_status()
    n = max(r.text.count("\n") - 1, 0)
    print(f"ZTF API: HTTP {r.status_code}, {n} rows ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    ee = simbad_coords("EE Cep")
    tyc = simbad_coords("TYC 2505-672-1")
    dasch_lightcurve("EE Cep", ee)
    ztf_lightcurve(ee)
