import argparse
import csv

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from daschlab.apiclient import ApiClient
from daschlab.refcat import _query_refcat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cl = ApiClient()
    rows = []
    tries = 0
    while len(rows) < a.n and tries < 10 * a.n:
        tries += 1
        ra = rng.uniform(0, 360)
        dec = np.degrees(np.arcsin(rng.uniform(-1, 1)))
        c = SkyCoord(ra * u.deg, dec * u.deg)
        cat = _query_refcat(cl, "apass", c, 2 * u.arcmin)
        ok = (cat["stdmag"] >= 10) & (cat["stdmag"] <= 14)
        if not ok.any():
            continue
        sub = cat[ok]
        i = int(np.argmin(sub["pos"].separation(c)))
        s = sub[i]
        rows.append({"id": s["ref_text"], "ra": f"{s['pos'].ra.deg:.6f}", "dec": f"{s['pos'].dec.deg:.6f}",
                     "mag": f"{float(s['stdmag']):.2f}"})
        print(f"{len(rows):2d} {s['ref_text']} mag {float(s['stdmag']):.2f}", flush=True)
    with open(a.out, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "ra", "dec", "mag"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} targets after {tries} tries to {a.out}")


if __name__ == "__main__":
    main()
