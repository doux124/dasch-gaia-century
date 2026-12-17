import argparse
import re
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from vsx_check import parse

import time
import urllib.parse
import urllib.request

HOME = pathlib.Path.home() / "r1-gaia-data" / "paper"
SRC = HOME / "release_v4_2026-12-12" / "mira_period_changes.csv"
URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def valid(txt):
    return "#Table" in txt and "QUERY_STATUS=ERROR" not in txt


def fetch(sid, ra, dec, raw):
    f = raw / f"{sid}.tsv"
    if f.exists():
        txt = f.read_text()
        if not valid(txt):
            raise SystemExit(f"{f} is a failed reply; move it to ~/Downloads/discard and rerun")
        return txt
    q = {"-source": "B/gcvs/gcvs_cat", "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": "15",
         "-out": "GCVS,VarType,Epoch,Year,l_Period,Period,n_Period,Ref1,Ref2",
         "-out.add": "_r", "-sort": "_r", "-out.max": "5"}
    url = URL + "?" + urllib.parse.urlencode(q)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                txt = r.read().decode("utf-8", "replace")
            if not valid(txt):
                raise RuntimeError("reply without a GCVS table section")
            f.write_text(txt)
            return txt
        except Exception as e:
            print(f"  {sid}: {e}; retry {attempt + 1}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(sid)


def _sexa(s, ra):
    s = s.strip().rstrip(":").strip()
    if not s:
        return np.nan
    sign = -1.0 if s[0] == "-" else 1.0
    s = s.lstrip("+-")
    v = float(s[0:2]) + float(s[2:4]) / 60 + (float(s[4:]) if s[4:] else 0.0) / 3600
    return v * 15 if ra else sign * v


def load_local(path):
    rows = []
    for line in pathlib.Path(path).read_text(encoding="latin-1").splitlines():
        f = line.split("|")
        if len(f) < 22:
            continue
        c = f[2].replace(":", " ").split()
        if len(c) < 2:
            continue
        per = f[10]
        mp = re.search(r"[0-9]+\.?[0-9]*", per)
        rf = f[13].split()
        rows.append({"GCVS": " ".join(f[1].replace("*", " ").split()), "VarType": f[3].strip(),
                     "Epoch": f[8].strip(), "Year": f[9].strip(),
                     "l_Period": per[:mp.start()].strip() if mp else "", "Period": mp.group(0) if mp else "",
                     "n_Period": per[mp.end():].strip() if mp else "",
                     "Ref1": rf[0] if rf else "", "Ref2": rf[1] if len(rf) > 1 else "",
                     "ra": _sexa(c[0], True), "dec": _sexa(c[1], False)})
    return pd.DataFrame(rows).dropna(subset=["ra", "dec"]).reset_index(drop=True)


def match_local(cat, ra, dec, rad=15.0, nmax=5):
    d2r = np.pi / 180
    near = cat[(cat.dec - dec).abs() < rad / 3600 + 1e-9]
    cosd = (np.sin(dec * d2r) * np.sin(near.dec * d2r)
            + np.cos(dec * d2r) * np.cos(near.dec * d2r) * np.cos((near.ra - ra) * d2r))
    sep = np.degrees(np.arccos(np.clip(cosd, -1, 1))) * 3600
    t = near.assign(_r=sep.round(2))
    return t[t._r <= rad].sort_values("_r").head(nmax).drop(columns=["ra", "dec"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--src", default=str(SRC.relative_to(HOME)), help="Mira table csv, relative to ~/r1-gaia-data/paper")
    ap.add_argument("--local", help="match against this GCVS text file (gcvs5.txt) instead of querying VizieR")
    a = ap.parse_args()
    od = HOME / f"gcvs_mira_{a.tag}"
    if (od / "gcvs_mira.csv").exists():
        raise SystemExit(f"{od}/gcvs_mira.csv exists; use a new tag")
    raw = od / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(HOME / a.src)
    cat = load_local(a.local) if a.local else None
    if cat is not None:
        print(f"{len(cat)} GCVS entries with coordinates in {a.local}")
        (od / "SOURCE.txt").write_text(f"GCVS matched locally (15 arcsec) against {a.local}\n")
    rows = []
    for _, r in m.iterrows():
        if cat is not None:
            t = match_local(cat, r.ra_deg, r.dec_deg)
            t.to_csv(raw / f"{r.gaia_dr4_source_id}.csv", index=False)
        else:
            t, _u = parse(fetch(r.gaia_dr4_source_id, r.ra_deg, r.dec_deg, raw))
        out = {"rank": r["rank"], "tier": r.tier, "name": r["name"], "n_gcvs": len(t)}
        if len(t):
            v = t.iloc[0]
            ep = pd.to_numeric(v.get("Epoch"), errors="coerce")
            out.update({"gcvs_name": v.get("GCVS"), "gcvs_type": v.get("VarType"), "gcvs_sep_arcsec": float(v["_r"]),
                        "gcvs_period_d": pd.to_numeric(v.get("Period"), errors="coerce"),
                        "gcvs_epoch_jd": ep + 2400000 if np.isfinite(ep) and ep < 1e6 else ep,
                        "gcvs_refs": f"{v.get('Ref1')} {v.get('Ref2')}".strip()})
            out["gcvs_epoch_year"] = 2000.0 + (out["gcvs_epoch_jd"] - 2451545.0) / 365.25 \
                if np.isfinite(out["gcvs_epoch_jd"]) else np.nan
        rows.append(out)
    g = pd.DataFrame(rows)
    keep = ["rank", "tier", "name", "gaia_dr4_source_id", "p_early_d", "year_early", "p_late_d", "year_late", "p_gaia_d", "p_ztf_d",
            "hand_grade", "literature"]
    g = m[keep].merge(g, on=["rank", "tier", "name"])
    g["gcvs_vs_early"] = g.gcvs_period_d / g.p_early_d - 1
    g.to_csv(od / "gcvs_mira.csv", index=False)
    pd.set_option("display.width", 220)
    print(g[["rank", "tier", "name", "gcvs_name", "gcvs_period_d", "gcvs_epoch_year", "p_early_d", "year_early",
             "p_late_d", "p_gaia_d", "p_ztf_d", "hand_grade", "literature", "gcvs_refs"]].round(1).to_string())


if __name__ == "__main__":
    main()
