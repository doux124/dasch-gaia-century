import argparse
import io
import json
import pathlib
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data" / "paper"
REL = HOME / "release_v7a_2026-12-15" / "eb_century_ephemerides.csv"
URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
RADIUS = 10.0
RATIOS = {"1": 1.0, "2": 2.0, "1/2": 0.5, "3": 3.0, "1/3": 1 / 3, "3/2": 1.5, "2/3": 2 / 3}
TOL = 2e-3


def fetch(sid, ra, dec, raw):
    f = raw / f"{sid}.tsv"
    if f.exists():
        return f.read_text()
    q = {"-source": "B/vsx/vsx", "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": f"{RADIUS}", "-out.all": "",
         "-out.add": "_r", "-sort": "_r", "-out.max": "20"}
    url = URL + "?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                txt = r.read().decode("utf-8", "replace")
            f.write_text(txt)
            time.sleep(0.3)
            return txt
        except Exception as e:
            print(f"  {sid}: {e}; retry {attempt + 1}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"VizieR failed for {sid}")


def parse(txt):
    lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame(), {}
    head = lines[0].split("\t")
    units = dict(zip(head, lines[1].split("\t")))
    body = [ln for ln in lines[3:] if not ln.startswith("-")]
    if not body:
        return pd.DataFrame(), units
    t = pd.read_csv(io.StringIO("\n".join(body)), sep="\t", names=head, dtype=str)
    return t.apply(lambda c: c.str.strip()), units


def ratio_class(p_ours, p_vsx):
    best, dev = None, np.inf
    for k, r in RATIOS.items():
        d = abs(p_ours / p_vsx / r - 1)
        if d < dev:
            best, dev = k, d
    return (best if dev < TOL else "other"), dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = HOME / f"vsx_{a.tag}"
    if (od / "vsx.csv").exists():
        raise SystemExit(f"{od}/vsx.csv exists; use a new tag")
    raw = od / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rel = pd.read_csv(REL)
    rows = []
    for i, r in rel.iterrows():
        sid = r.gaia_dr4_source_id
        t, units = parse(fetch(sid, r.ra_deg, r.dec_deg, raw))
        out = {"gaia_dr4_source_id": sid, "name": r["name"], "n_vsx": len(t)}
        if len(t):
            v = t.iloc[0]
            pv = pd.to_numeric(v.get("Period"), errors="coerce")
            scale = {"arcmin": 60.0, "deg": 3600.0}.get(units.get("_r", "").strip(), 1.0)
            out.update({"vsx_name": v.get("Name"), "vsx_oid": v.get("OID"), "vsx_sep_arcsec": float(v["_r"]) * scale,
                "vsx_type": v.get("Type"), "vsx_flag": v.get("V"), "vsx_period_d": pv,
                "vsx_max": v.get("max"), "vsx_min": v.get("min")})
            p_ours = r.p_century_d if np.isfinite(r.p_century_d) else r.p_gaia_d
            if np.isfinite(pv) and pv > 0:
                c, d = ratio_class(p_ours, pv)
                out.update({"vsx_class": c, "vsx_frac_dev": d})
        rows.append(out)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rel)}", flush=True)
    v = pd.DataFrame(rows)
    m = rel[["gaia_dr4_source_id", "known_variable_outside_gaia", "p_published_d", "period_verdict",
             "equal_eclipses_gaia_model", "p_century_d"]].merge(v, on="gaia_dr4_source_id")
    m.to_csv(od / "vsx.csv", index=False)
    inv = m.n_vsx > 0
    unknown = ~m.known_variable_outside_gaia.astype(bool)
    summ = {
        "n": int(len(m)), "in_vsx": int(inv.sum()), "with_vsx_period": int(m.vsx_period_d.notna().sum()),
        "vsx_class_counts": m.vsx_class.value_counts().to_dict(),
        "simbad_unknown": int(unknown.sum()), "simbad_unknown_in_vsx": int((unknown & inv).sum()),
        "simbad_unknown_vsx_period": int((unknown & m.vsx_period_d.notna()).sum()),
        "simbad_unknown_not_in_vsx": int((unknown & ~inv).sum()),
        "sep_arcsec_quantiles": m.vsx_sep_arcsec.quantile([0.5, 0.9, 1.0]).round(2).tolist(),
        "multi_within_radius": int((m.n_vsx > 1).sum()),
    }
    (od / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
