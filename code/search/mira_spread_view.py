import argparse
import json
import pathlib
import shutil
import sys

import pandas as pd

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"


def view(df, spread):
    for era in ("early", "late"):
        col = f"boot_{spread}_{era}"
        if col not in df.columns:
            sys.exit(f"{col} missing: the source was not run with --spread-all")
        df[f"boot_{era}"] = df[col]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--jitter-src", default="", help="null to convert as well (omit for a seed replicate)")
    ap.add_argument("--spread", required=True, choices=["sd", "mad", "q90"])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    src, out = DATA / "search" / f"mira_{a.src}", DATA / "search" / f"mira_{a.tag}"
    if out.exists():
        sys.exit(f"{out} exists; outputs are never overwritten")
    out.mkdir()
    view(pd.read_parquet(src / "stars.parquet"), a.spread).to_parquet(out / "stars.parquet", index=False)
    shutil.copy2(src / "blocks.parquet", out / "blocks.parquet")
    info = {"search_source": f"mira_{a.src}", "spread": a.spread}
    if a.jitter_src:
        js, jo = DATA / "clean" / f"mira_jitter_{a.jitter_src}", DATA / "clean" / f"mira_jitter_{a.tag}"
        if jo.exists():
            sys.exit(f"{jo} exists; outputs are never overwritten")
        jo.mkdir()
        view(pd.read_parquet(js / "runs.parquet"), a.spread).to_parquet(jo / "runs.parquet", index=False)
        shutil.copy2(js / "report.json", jo / "report.json")
        info["null_source"] = f"mira_jitter_{a.jitter_src}"
        (jo / "view.json").write_text(json.dumps(info, indent=1))
    (out / "view.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), "->", out)


if __name__ == "__main__":
    main()
