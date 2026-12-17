import argparse
import csv
import io
import pathlib
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from run_adql import SessionExpired, check_session, load_session

DATA_URL = "https://gea.esac.esa.int/data-server/data"
OUT = pathlib.Path.home() / "r1-gaia-data" / "gaia_dr4" / "epoch_phot"
WAITS = (30, 60, 120, 300, 600, 900, 900)
PAUSE_S = 2.0
FIELDS = ["batch", "n_ids", "n_files", "bytes", "seconds", "utc", "first_id"]


def fetch(ids, cookie=None):
    hdr = {"Cookie": cookie} if cookie else {}
    last = None
    for wait in (0,) + WAITS:
        if wait:
            print(f"  retry in {wait} s after: {last[:160]}", file=sys.stderr, flush=True)
            time.sleep(wait)
        t0 = time.time()
        try:
            r = requests.post(DATA_URL, headers=hdr, data={"RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY", "DATA_STRUCTURE": "DATAMODEL_STANDARD",
                                              "RELEASE": "Gaia DR4", "FORMAT": "csv", "ID": ",".join(map(str, ids))},
                              timeout=600)
        except requests.RequestException as e:
            last = f"network error: {e}"
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            continue
        if r.status_code != 200 or not r.content.startswith(b"PK"):
            raise RuntimeError(f"HTTP {r.status_code}, not a zip: {r.text[:500]}")
        return r.content, time.time() - t0
    raise RuntimeError(f"gave up after retries: {last}")


def load_ids(path):
    if str(path).endswith(".csv"):
        with open(path, newline="") as fh:
            return [int(r["id"].removeprefix("gdr4_")) for r in csv.DictReader(fh)]
    d = pd.read_parquet(path)
    d.columns = d.columns.str.lower()
    return d["source_id"].astype("int64").tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("--run", required=True)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1, help="requests at a time (at most 2)")
    a = ap.parse_args()
    sess = load_session()
    if sess:
        try:
            check_session(sess)
        except (SessionExpired, RuntimeError) as e:
            if a.batch > 50:
                raise
            print(f"  {e}; continuing anonymously (batches of {a.batch})", file=sys.stderr, flush=True)
            sess = None
    if a.batch > (5000 if sess else 50):
        sys.exit(f"DataLink allows at most {5000 if sess else 50} sources per request ({'logged in' if sess else 'anonymous'})")

    ids = list(dict.fromkeys(load_ids(a.targets)))
    d = OUT / a.run
    d.mkdir(parents=True, exist_ok=True)
    man = d / "manifest.csv"
    new = not man.exists()
    batches = [ids[i:i + a.batch] for i in range(0, len(ids), a.batch)]
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2] = batches[-2] + batches.pop()
    print(f"{len(ids):,} sources in {len(batches)} batches -> {d}", flush=True)
    lock, stop = threading.Lock(), threading.Event()
    with open(man, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()

        def one(k):
            b, f = batches[k], d / f"batch_{k:05d}.zip"
            if f.exists() or stop.is_set():
                return
            try:
                content, el = fetch(b, sess['data_cookie'] if sess else None)
            except Exception:
                stop.set()
                raise
            n_files = len(zipfile.ZipFile(io.BytesIO(content)).namelist())
            f.with_suffix(".part").write_bytes(content)
            f.with_suffix(".part").rename(f)
            with lock:
                w.writerow({"batch": k, "n_ids": len(b), "n_files": n_files, "bytes": len(content), "seconds": round(el, 1),
                            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "first_id": b[0]})
                fh.flush()
                print(f"batch {k + 1}/{len(batches)}: {n_files}/{len(b)} files, {len(content) / 1e3:.0f} kB, {el:.0f} s",
                      flush=True)
            time.sleep(PAUSE_S)

        with ThreadPoolExecutor(min(a.workers, 2)) as ex:
            for _ in ex.map(one, range(len(batches))):
                pass
    print("done")


if __name__ == "__main__":
    main()
