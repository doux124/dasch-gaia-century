import argparse
import json
import pathlib
import subprocess
import sys

import pandas as pd

HOME = pathlib.Path.home() / "r1-gaia-data"
S = HOME / "dasch" / "search"
CODE = pathlib.Path(__file__).resolve().parents[1]
PY = str(pathlib.Path.home() / "venvs" / "r1-gaia" / "bin" / "python")
sys.path.insert(0, str(CODE / "search"))
from mira_rank_v2 import reliable

BASE = "error == '' and mira_like and sat_frac <= 0.5 and n_series20 >= 2 and gaia_rel_err < 0.02"


def run(*args):
    r = subprocess.run([PY, "-I", *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-2000:])


def both_set(tag):
    st = pd.read_parquet(S / f"mira_{tag}" / "stars.parquet")
    st["error"] = st.error.fillna("")
    for era in ("early", "late"):
        st[f"rel_{era}"] = reliable(st, era)
    b = st.query(BASE)
    return set(b[b.rel_early & b.rel_late].id)


def passes(tag):
    c = pd.read_csv(S / f"mira_{tag}" / "candidates_v3.csv")
    c["id"] = c.id.str.strip()
    return c[c.tier.isin(["A", "B", "C"])]


def alias_flags(tag, p):
    bl = pd.read_parquet(S / f"mira_{tag}" / "blocks.parquet")
    out = []
    for r in p.itertuples():
        b = bl[bl.id == r.id]
        be, bla = b[b.mid_year < 1953].period.median(), b[b.mid_year > 1968].period.median()
        out.append(abs(r.P_early / be - 1) > 0.03 or abs(r.P_late / bla - 1) > 0.03)
    return pd.Series(out, index=p.index)


def summary(tag, rep_tag):
    rk = json.loads((S / f"mira_{tag}" / "rank_v3.json").read_text())
    p, q = passes(tag), passes(rep_tag)
    a, b = both_set(tag), both_set(rep_tag)
    p = p.assign(alias=alias_flags(tag, p))
    same_tier = p.merge(q[["id", "tier"]], on="id", how="left", suffixes=("", "_rep"))
    return {"n_both": len(a), "n_both_rep": len(b), "both_shared": len(a & b), "both_only_one_seed": len(a ^ b),
            "threshold": rk["threshold_abs_rate_dd"], "n_null_both": rk["n_null_both"],
            "expected_false": rk["expected_false_ABC"], "passes": len(p), "tiers": p.tier.value_counts().to_dict(),
            "passes_rep": len(q), "passes_shared": len(set(p.id) & set(q.id)),
            "passes_same_tier": int((same_tier.tier == same_tier.tier_rep).sum()),
            "alias_flagged": int(p.alias.sum()), "alias_flagged_by_tier": p[p.alias].tier.value_counts().to_dict()}, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="tag of the --spread-all search; its replicate is <src minus date>s_...")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    od = HOME / "paper" / f"mira_spread_compare_{a.tag}"
    if od.exists():
        sys.exit(f"{od} exists; outputs are never overwritten")
    stem, date = a.src.split("_", 1)
    rep_src = f"{stem}s_{date}"
    res, rows = {}, []
    for rule in ("sd", "mad", "q90"):
        t, tr = f"{stem}{rule}_{date}", f"{stem}{rule}s_{date}"
        if not (S / f"mira_{t}").exists():
            run(str(CODE / "search" / "mira_spread_view.py"), "--src", a.src, "--jitter-src", a.src, "--spread", rule,
                "--tag", t)
            run(str(CODE / "search" / "mira_spread_view.py"), "--src", rep_src, "--spread", rule, "--tag", tr)
            for x in (t, tr):
                run(str(CODE / "search" / "mira_rank_v2.py"), "--tag", x, "--jitter-tag", t, "--n-plots", "0")
                run(str(CODE / "search" / "mira_rank_v3.py"), "--tag", x, "--jitter-tag", t, "--n-plots", "0")
        res[rule], p = summary(t, tr)
        rows.append(p.assign(rule=rule)[["rule", "rank", "tier", "id", "rate_dd", "P_early", "P_late", "p_gaia",
                                         "alias"]])
    for lab, t, tr in (("sd20_6dec", "v2_2026-12-06", None), ("mad200_15dec", "v3_2026-12-15", "v3s_2026-12-15")):
        if tr:
            res[lab], p = summary(t, tr)
        else:
            p = passes(t)
            p = p.assign(alias=alias_flags(t, p))
            rk = json.loads((S / f"mira_{t}" / "rank_v3.json").read_text())
            res[lab] = {"n_both": len(both_set(t)), "threshold": rk["threshold_abs_rate_dd"], "passes": len(p),
                        "tiers": p.tier.value_counts().to_dict(), "alias_flagged": int(p.alias.sum())}
        rows.append(p.assign(rule=lab)[["rule", "rank", "tier", "id", "rate_dd", "P_early", "P_late", "p_gaia",
                                        "alias"]])
    od.mkdir(parents=True)
    (od / "compare.json").write_text(json.dumps(res, indent=1, default=float))
    pd.concat(rows).to_csv(od / "passes.csv", index=False)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
