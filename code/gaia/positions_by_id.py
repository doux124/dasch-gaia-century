import argparse
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from run_adql import OUT_DIR, check_session, load_session, run

SQL = pathlib.Path(__file__).parent / "positions_by_id.sql"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1000)
    a = ap.parse_args()

    pq, meta = OUT_DIR / f"{a.out}.parquet", OUT_DIR / f"{a.out}.meta.json"
    if pq.exists() or meta.exists():
        sys.exit(f"{pq.name} exists; outputs are never overwritten")
    bdir = OUT_DIR / f"{a.out}_batches"
    bdir.mkdir(parents=True, exist_ok=True)
    src = pd.read_parquet(a.inp)
    src.columns = src.columns.str.lower()
    ids = src["source_id"].astype("int64").drop_duplicates().tolist()
    template = SQL.read_text()
    sess = load_session()
    if sess:
        check_session(sess)
    batches = [ids[i:i + a.batch] for i in range(0, len(ids), a.batch)]
    t0 = time.time()
    for k, b in enumerate(batches):
        f = bdir / f"batch_{k:04d}.parquet"
        if f.exists():
            continue
        tab, overflow, el = run(template.format(ids=", ".join(map(str, b))))
        df = tab.to_pandas()
        df.columns = df.columns.str.lower()
        df.to_parquet(f.with_suffix(".part"), index=False)
        f.with_suffix(".part").rename(f)
        print(f"batch {k + 1}/{len(batches)}: {len(df)} of {len(b)} found, {el:.1f} s", flush=True)
    out = pd.concat([pd.read_parquet(f) for f in sorted(bdir.glob("batch_*.parquet"))], ignore_index=True)
    missing = sorted(set(ids) - set(out["source_id"].astype("int64")))
    out.to_parquet(pq, index=False)
    meta.write_text(json.dumps({"input": str(a.inp), "sql_file": SQL.name, "ids": len(ids), "rows": len(out),
                                "missing": len(missing), "missing_ids_first20": missing[:20], "batches": len(batches),
                                "seconds": round(time.time() - t0, 1),
                                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
    print(f"{a.out}: {len(out):,} rows for {len(ids):,} ids ({len(missing)} missing)")


if __name__ == "__main__":
    main()
