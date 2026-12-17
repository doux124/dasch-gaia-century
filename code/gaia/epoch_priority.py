import pathlib
import sys

import pandas as pd

D = pathlib.Path.home() / "r1-gaia-data" / "dasch"
OUT = D / "targets" / "epoch_priority_2026-12-07.csv"


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; outputs are never overwritten")
    eb = pd.read_parquet(D / "search" / "eb_v1_2026-12-06" / "stars.parquet")
    eb = eb[eb.error.fillna("") == ""]
    a2 = pd.read_parquet(D / "search" / "a2_v1_2026-12-06" / "stars.parquet")
    a2 = a2[a2.error.fillna("") == ""]
    ebp = set(pd.read_csv(D / "search" / "eb_v1_2026-12-06" / "candidates.csv").id)
    parts = [
        (1, eb[eb.id.isin(ebp)].sort_values("score", ascending=False)),
        (2, a2[a2["pass"]].sort_values("z", ascending=False)),
        (3, eb[~eb.id.isin(ebp)].sort_values("score", ascending=False)),
        (4, a2[~a2["pass"]].sort_values("z", ascending=False)),
    ]
    out = pd.concat([p[["id"]].assign(group=g) for g, p in parts], ignore_index=True).drop_duplicates("id")
    out.insert(0, "rank", range(1, len(out) + 1))
    out.to_csv(OUT, index=False)
    print(out.group.value_counts().sort_index().to_dict(), f"-> {OUT}")


if __name__ == "__main__":
    main()
