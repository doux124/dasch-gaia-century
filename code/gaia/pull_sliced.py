import argparse
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from run_adql import OUT_DIR, ROW_CAP, QueryTimeout, check_session, load_session, run

PAUSE_S = 2.0


def span(level):
    return 2 ** 35 * 4 ** (12 - level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sql")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--max-level", type=int, default=5)
    a = ap.parse_args()

    pq, meta = OUT_DIR / f"{a.out}.parquet", OUT_DIR / f"{a.out}.meta.json"
    if pq.exists() or meta.exists():
        sys.exit(f"{pq.name} exists; outputs are never overwritten")
    sdir = OUT_DIR / f"{a.out}_slices"
    sdir.mkdir(parents=True, exist_ok=True)
    template = pathlib.Path(a.sql).read_text()
    sess = load_session()
    if sess:
        check_session(sess)

    todo = [(a.level, p) for p in range(12 * 4 ** a.level)]
    done_files, n_split, t0 = [], 0, time.time()
    while todo:
        level, p = todo.pop(0)
        f = sdir / f"L{level}_{p:06d}.parquet"
        children = [(level + 1, 4 * p + c) for c in range(4)]
        if f.exists():
            done_files.append(f)
            continue
        if (sdir / f"L{level}_{p:06d}.split").exists():
            todo[0:0] = children
            continue
        lo, hi = p * span(level), (p + 1) * span(level)
        try:
            tab, overflow, el = run(template.format(lo=lo, hi=hi))
        except QueryTimeout as e:
            if level >= a.max_level:
                sys.exit(f"L{level} pixel {p} still times out at the deepest level ({e}); stopping")
            (sdir / f"L{level}_{p:06d}.split").write_text(str(e))
            todo[0:0] = children
            n_split += 1
            print(f"L{level} {p}: timed out, split into 4", flush=True)
            continue
        if overflow or (sess is None and len(tab) >= ROW_CAP):
            (sdir / f"L{level}_{p:06d}.split").write_text("row cap")
            todo[0:0] = children
            continue
        df = tab.to_pandas()
        df.columns = df.columns.str.lower()
        for c in df.columns:
            if df[c].dtype == object and len(df) and hasattr(df[c].iloc[0], "tolist"):
                df[c] = df[c].map(lambda v: v.tolist() if hasattr(v, "tolist") else v)
        df.to_parquet(f.with_suffix(".part"), index=False)
        f.with_suffix(".part").rename(f)
        done_files.append(f)
        print(f"L{level} {p}: {len(df)} rows in {el:.1f} s ({len(done_files)} slices done, {len(todo)} to go)", flush=True)
        time.sleep(PAUSE_S)

    parts = [pd.read_parquet(f) for f in sorted(done_files)]
    out = pd.concat([x for x in parts if len(x)], ignore_index=True)
    out.to_parquet(pq, index=False)
    meta.write_text(json.dumps({"sql_file": pathlib.Path(a.sql).name, "query_template": template, "start_level": a.level,
                                "slices": len(done_files), "splits": n_split, "rows": len(out),
                                "seconds": round(time.time() - t0, 1),
                                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
    print(f"{a.out}: {len(out):,} rows from {len(done_files)} slices ({n_split} splits)")


if __name__ == "__main__":
    main()
