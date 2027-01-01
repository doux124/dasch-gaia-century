import hashlib
import json
import os
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "paper"))
from vsx_check import fetch, parse

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

TAG = os.environ.get("R1_CLS_TAG", "v1")
OD = pathlib.Path.home() / "r1-gaia-data" / "ml" / f"cls_{TAG}" / f"train_{TAG}"
RAW = pathlib.Path.home() / "r1-gaia-data" / "ml" / "cls_v1" / "train_v1" / "vsx_raw"


def main():
    oof = pd.read_parquet(OD / "oof.parquet")
    st = pd.read_parquet(pathlib.Path.home() / "r1-gaia-data" / "ml" / "rows_v1" / "stars.parquet",
                         columns=["id", "G", "bp_rp"])
    d = oof.merge(st, on="id", how="left")
    pcol = "p_var" if "p_var" in d.columns else None
    if pcol is None:
        d["p_var"] = 1 - d["p_ens_D"]
    c = d[d.tier == "D"] if "tier" in d.columns else d[d.label == "D"]
    hi = c[c.p_var > 0.9].assign(group="called_variable")
    lo = c[c.p_var < 0.5].sample(len(hi), random_state=SEED).assign(group="called_constant")
    s = pd.concat([hi, lo], ignore_index=True)
    raw = RAW
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in s.itertuples():
        t, _ = parse(fetch(r.id, r.ra, r.dec, raw))
        if len(t):
            x = t.iloc[0]
            rows.append({"id": r.id, "vsx_name": x.get("Name"), "vsx_type": x.get("Type"), "vsx_period": x.get("Period"),
                         "vsx_sep": x.get("_r")})
        else:
            rows.append({"id": r.id})
    v = s.merge(pd.DataFrame(rows), on="id", how="left")
    v.to_csv(OD / "controls_vsx.csv", index=False)
    out = {}
    for g, x in v.groupby("group"):
        out[g] = {"n": int(len(x)), "in_vsx": int(x.vsx_name.notna().sum()),
                  "types": x.vsx_type.value_counts().to_dict()}
    (OD / "controls_vsx.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    pd.set_option("display.width", 250)
    print(v[v.group == "called_variable"].sort_values("p_var", ascending=False)[
        ["id", "p_var", "G", "bp_rp", "vsx_name", "vsx_type", "vsx_period", "vsx_sep"]].to_string(index=False))


if __name__ == "__main__":
    main()
