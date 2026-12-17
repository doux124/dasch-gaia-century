import argparse
import csv
import gzip
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u

from daschlab.apiclient import ApiClient
from daschlab.refcat import _query_refcat

DATA = pathlib.Path.home() / "r1-gaia-data" / "dasch"
LC_DIR = DATA / "lc"
STATUS_DIR = DATA / "status"
REFCAT = "apass"
MATCH_RADIUS = 5.0 * u.arcsec
MAG_TOL = 2.0
PAUSE_S = 0.5
RETRY_WAITS = (5, 15, 45)
MAX_CONSECUTIVE_FAILS = 5

STATUS_FIELDS = ["id", "status", "ref_text", "gsc_bin_index", "ref_number", "sep_arcsec",
                 "stdmag", "input_mag", "n_lines", "bytes_gz", "t_cat_s", "t_lc_s", "error", "utc"]

_local = threading.local()
_lock = threading.Lock()
_consecutive_fails = 0
_stop = threading.Event()


HTTP_TIMEOUT = (20, 180)


class TimeoutApiClient(ApiClient):
    def _invoke_web(self, endpoint, payload, method):
        url = f"{self.base_url}{endpoint}"
        headers = {"User-Agent": "daschlab", "Accept": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        try:
            with requests.request(method, url, json=payload, headers=headers, allow_redirects=False,
                                  timeout=HTTP_TIMEOUT) as resp:
                return resp.json()
        except Exception as e:
            raise Exception(f"error invoking web API {method} {url}: {e}") from e


def client():
    if not hasattr(_local, "client"):
        _local.client = TimeoutApiClient()
    return _local.client


def with_retries(fn):
    for i, wait in enumerate((0,) + RETRY_WAITS):
        if wait:
            time.sleep(wait)
        try:
            return fn()
        except Exception as e:
            last = e
    raise last


def fetch_one(row):
    out = {k: "" for k in STATUS_FIELDS}
    out.update(id=row["id"], input_mag=row.get("mag", ""), utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    c = SkyCoord(float(row["ra"]) * u.deg, float(row["dec"]) * u.deg)
    t0 = time.time()
    cat = with_retries(lambda: _query_refcat(client(), REFCAT, c, MATCH_RADIUS))
    out["t_cat_s"] = f"{time.time() - t0:.2f}"
    if len(cat) == 0:
        out["status"] = "nomatch"
        return out
    sep = cat["pos"].separation(c).to(u.arcsec).value
    pick = int(np.argmin(sep))
    if row.get("mag") and len(cat) > 1:
        dm = np.abs(np.asarray(cat["stdmag"], dtype=float) - float(row["mag"]))
        dm[~np.isfinite(dm)] = 99.0
        pick = int(np.argmin(dm + sep / MATCH_RADIUS.value))
    src = cat[pick]
    if row.get("mag") and np.isfinite(float(src["stdmag"])) and abs(float(src["stdmag"]) - float(row["mag"])) > MAG_TOL:
        out["error"] = f"flag: APASS stdmag differs from input mag by more than {MAG_TOL} mag"
    out.update(ref_text=src["ref_text"], gsc_bin_index=int(src["gsc_bin_index"]), ref_number=int(src["ref_number"]),
               sep_arcsec=f"{sep[pick]:.2f}", stdmag=f"{float(src['stdmag']):.2f}")
    payload = {"refcat": REFCAT, "gsc_bin_index": int(src["gsc_bin_index"]), "ref_number": int(src["ref_number"])}

    def get_lc():
        data = client().invoke("/dasch/dr7/lightcurve", payload)
        if not isinstance(data, list):
            raise Exception(f"lightcurve API returned {str(data)[:200]}")
        return data

    t1 = time.time()
    lines = with_retries(get_lc)
    out["t_lc_s"] = f"{time.time() - t1:.2f}"
    path = LC_DIR / f"{row['id']}.csv.gz"
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    tmp.rename(path)
    out.update(status="ok", n_lines=len(lines), bytes_gz=path.stat().st_size)
    return out


def load_lightcurve(path):
    from daschlab.lightcurves import Lightcurve, _postproc_phot_table, _tabulate_phot_data
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    return _postproc_phot_table(Lightcurve, _tabulate_phot_data(lines))


def done_ids():
    done = set()
    for f in STATUS_DIR.glob("*.csv"):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["status"] in ("ok", "nomatch"):
                    done.add(r["id"])
    return done


def worker(row, writer, fh):
    global _consecutive_fails
    if _stop.is_set():
        return None
    try:
        res = fetch_one(row)
    except Exception as e:
        res = {k: "" for k in STATUS_FIELDS}
        res.update(id=row["id"], status="error", error=str(e)[:300],
                   utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with _lock:
        writer.writerow(res)
        fh.flush()
        _consecutive_fails = _consecutive_fails + 1 if res["status"] == "error" else 0
        if _consecutive_fails >= MAX_CONSECUTIVE_FAILS:
            _stop.set()
    time.sleep(PAUSE_S)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("--run", required=True, help="name for this run's status file")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    LC_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    status_path = STATUS_DIR / f"{a.run}.csv"
    if status_path.exists():
        sys.exit(f"{status_path} exists; pick a new --run name (status files are never overwritten)")

    with open(a.targets, newline="") as fh:
        rows = list(csv.DictReader(fh))
    skip = done_ids()
    todo = [r for r in rows if r["id"] not in skip]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rows)} targets, {len(rows) - len(todo)} already done or beyond --limit, fetching {len(todo)} with {a.workers} worker(s)", flush=True)

    t0 = time.time()
    n_ok = n_err = 0
    with open(status_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=STATUS_FIELDS)
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(worker, r, writer, fh) for r in todo]
            for f in as_completed(futs):
                res = f.result()
                if res is None:
                    continue
                n_ok += res["status"] == "ok"
                n_err += res["status"] == "error"
                done = n_ok + n_err
                if done and done % 10 == 0:
                    rate = done / (time.time() - t0) * 86400
                    print(f"{done}/{len(todo)} done, {n_err} errors, about {rate:,.0f} targets a day", flush=True)
    el = time.time() - t0
    print(f"finished: {n_ok} ok, {n_err} errors in {el:.0f} s, about {len(todo) / max(el, 1) * 86400:,.0f} targets a day"
          + ("; STOPPED after repeated failures" if _stop.is_set() else ""), flush=True)


if __name__ == "__main__":
    main()
