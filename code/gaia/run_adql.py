import argparse
import io
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

import requests
from astropy.table import Table

TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
TAP_ASYNC = "https://gea.esac.esa.int/tap-server/tap/async"
SESSION_FILE = pathlib.Path.home() / "r1-gaia-data" / ".gaia_session.json"
OUT_DIR = pathlib.Path.home() / "r1-gaia-data" / "gaia_dr4"
ROW_CAP = 50_000
RETRY_WAITS = (30, 60, 120, 300, 600, 900, 900)


class QueryTimeout(RuntimeError):
    pass


class SessionExpired(RuntimeError):
    pass


def load_session():
    if not SESSION_FILE.exists():
        return None
    return json.loads(SESSION_FILE.read_text())


def check_session(sess):
    last = None
    for wait in (0, 30, 120, 300):
        if wait:
            print(f"  session check: retry in {wait} s after: {last}", file=sys.stderr, flush=True)
            time.sleep(wait)
        try:
            r = requests.post(TAP_SYNC, headers={"Cookie": sess["tap_cookie"]}, timeout=300,
                              data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                    "QUERY": "SELECT TOP 50001 source_id FROM gaiadr4.vari_eclipsing_binary"})
        except requests.RequestException as e:
            last = f"network error: {str(e)[:120]}"
            continue
        if r.status_code in (401, 403) or (r.status_code == 200 and r.text.count("\n") < 50001):
            raise SessionExpired("the Gaia archive session has expired or failed: run code/gaia/gaia_login.py again")
        if r.status_code == 200:
            return
        last = f"HTTP {r.status_code} {r.reason}"
    raise RuntimeError(f"the Gaia archive did not answer the session check ({last}); the login may still be fine")


def run_async(query, cookie, max_wait=2.5 * 3600):
    hdr = {"Cookie": cookie}
    last = None
    for wait in (0,) + RETRY_WAITS:
        if wait:
            print(f"  retry in {wait} s after: {last[:160]}", file=sys.stderr, flush=True)
            time.sleep(wait)
        try:
            r = requests.post(TAP_ASYNC, headers=hdr, allow_redirects=False, timeout=150,
                              data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "PHASE": "RUN",
                                    "QUERY": query})
        except requests.RequestException as e:
            last = f"network error: {e}"
            continue
        if r.status_code in (303, 302, 200, 201) and r.headers.get("Location"):
            job = r.headers["Location"]
            break
        last = f"HTTP {r.status_code}: {r.text[:300]}"
    else:
        raise RuntimeError(f"could not submit the async job: {last}")
    print(f"  async job {job.rsplit('/', 1)[-1]} submitted", file=sys.stderr, flush=True)
    t0, phase, delay = time.time(), "", 5
    while time.time() - t0 < max_wait:
        time.sleep(delay)
        delay = min(delay * 1.5, 60)
        try:
            phase = requests.get(f"{job}/phase", headers=hdr, timeout=60).text.strip()
        except requests.RequestException:
            continue
        if phase in ("COMPLETED", "ERROR", "ABORTED"):
            break
    el = time.time() - t0
    if phase != "COMPLETED":
        err = ""
        try:
            err = requests.get(f"{job}/error", headers=hdr, timeout=60).text[:1500]
        except requests.RequestException:
            pass
        if phase == "ABORTED" or "timeout" in err.lower() or "aborted" in err.lower():
            raise QueryTimeout(f"async job {phase} after {el:.0f} s: {err[:300]}")
        raise RuntimeError(f"async job ended in phase '{phase}' after {el:.0f} s: {err}")
    body = requests.get(f"{job}/results/result", headers=hdr, timeout=1800).content
    overflow = b'value="OVERFLOW"' in body[-5000:] or b'value="OVERFLOW"' in body[:5000]
    return Table.read(io.BytesIO(body), format="votable"), overflow, el


def run(query, timeout=150, anonymous=False):
    sess = None if anonymous else load_session()
    if sess:
        return run_async(query, sess["tap_cookie"])
    last = None
    for wait in (0,) + RETRY_WAITS:
        if wait:
            print(f"  retry in {wait} s after: {last[:160]}", file=sys.stderr, flush=True)
            time.sleep(wait)
        t0 = time.time()
        try:
            r = requests.post(TAP_SYNC, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                              "QUERY": query}, timeout=timeout)
        except requests.RequestException as e:
            last = f"network error: {e}"
            continue
        el = time.time() - t0
        if r.status_code == 429 or r.status_code >= 500:
            msg = r.text
            if "<li><b>Message: </b>" in msg:
                msg = msg.split("<li><b>Message: </b>", 1)[1].split("</li>", 1)[0]
            last = f"HTTP {r.status_code}: {msg[:300]}"
            continue
        body = r.content
        if r.status_code == 408 or b"Job timeout/aborted" in body[:3000]:
            raise QueryTimeout(f"archive time limit hit after {el:.0f} s")
        if b'value="ERROR"' in body[:3000]:
            raise RuntimeError(f"query error (HTTP {r.status_code}): {r.text[:1500]}")
        overflow = b'value="OVERFLOW"' in body[-5000:] or b'value="OVERFLOW"' in body[:5000]
        tab = Table.read(io.BytesIO(body), format="votable")
        return tab, overflow, el
    raise RuntimeError(f"gave up after retries: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sql")
    ap.add_argument("--out", required=True)
    ap.add_argument("--param", action="append", default=[], help="KEY=VALUE substituted for {KEY} in the query")
    ap.add_argument("--anonymous", action="store_true",
                    help="ignore any saved session and run as an anonymous sync query (60 s, 50,000 rows)")
    a = ap.parse_args()

    query = pathlib.Path(a.sql).read_text()
    params = dict(p.split("=", 1) for p in a.param)
    if params:
        query = query.format(**params)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pq, meta = OUT_DIR / f"{a.out}.parquet", OUT_DIR / f"{a.out}.meta.json"
    if pq.exists() or meta.exists():
        sys.exit(f"{pq.name} exists; pick a new --out name (outputs are never overwritten)")

    sess = None if a.anonymous else load_session()
    if sess:
        check_session(sess)
    tab, overflow, el = run(query, anonymous=a.anonymous)
    overflow = overflow or (sess is None and len(tab) >= ROW_CAP)
    df = tab.to_pandas()
    df.columns = df.columns.str.lower()
    for c in df.columns:
        if df[c].dtype == object and len(df) and hasattr(df[c].iloc[0], "tolist"):
            df[c] = df[c].map(lambda v: v.tolist() if hasattr(v, "tolist") else v)
    df.to_parquet(pq, index=False)
    info = {"sql_file": str(pathlib.Path(a.sql).name), "params": params, "query": query, "rows": len(df),
            "overflow": overflow, "seconds": round(el, 1), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": TAP_ASYNC if sess else TAP_SYNC, "logged_in_as": sess["user"] if sess else None,
            "columns": list(df.columns)}
    meta.write_text(json.dumps(info, indent=1))
    print(f"{a.out}: {len(df):,} rows in {el:.1f} s" + ("  OVERFLOW: hit the row cap, split this query" if overflow else ""))
    sys.exit(2 if overflow else 0)


if __name__ == "__main__":
    main()
