import argparse
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

ML = pathlib.Path.home() / "r1-gaia-data" / "ml"
SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)
EDGES = [10, 20, 40, 80]
LABELS = ["<10", "10-19", "20-39", "40-79", ">=80"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--n-boot", type=int, default=400)
    a = ap.parse_args()
    od = ML / f"fade_{a.tag}"
    d = pd.concat([pd.read_parquet(f) for f in sorted(od.glob("res_*"))])
    d = d[d.kind == "control"]
    null = d[d.depth == 0].set_index("sid").sort_index()
    sids = null.index.values
    n = len(sids)
    inj = d[d.depth >= 1]
    star = np.searchsorted(sids, inj.sid)
    size = np.digitize(inj.n_inside, EDGES)
    z0, z1 = {}, {}
    for k in ("v1", "bp"):
        z0[k] = null[f"z_{k}"].where(null[f"ns_{k}"] >= 2, -np.inf).values
        near = (inj[f"cen_{k}"] - inj.cen_inj).abs() <= (inj.dur_inj + inj[f"dur_{k}"]) / 2
        z1[k] = inj[f"z_{k}"].where(near & (inj[f"ns_{k}"] >= 2), -np.inf).values

    def recovery(weight):
        idx = np.repeat(np.arange(n), weight)
        w = weight[star]
        total = np.bincount(size, w, 5)
        return {k: 100 * np.bincount(size, w * (z1[k] >= np.quantile(z0[k][idx], 0.99)), 5) / total for k in z0}

    best = recovery(np.ones(n, int))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(a.n_boot):
        r = recovery(np.bincount(rng.integers(0, n, n), minlength=n))
        boot.append(r["bp"] - r["v1"])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out = {lab: {"fixed": best["v1"][i], "plate": best["bp"][i], "gain": best["bp"][i] - best["v1"][i], "lo95": lo[i], "hi95": hi[i]}
           for i, lab in enumerate(LABELS)}
    (od / "gain_boot.json").write_text(json.dumps({"n_controls": n, "gain": out}, indent=1))
    for lab, r in out.items():
        print(f"{lab:6s} {r['fixed']:.1f} {r['plate']:.1f} gain {r['gain']:.1f} ({r['lo95']:.1f} to {r['hi95']:.1f})")


if __name__ == "__main__":
    main()
