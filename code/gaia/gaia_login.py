import argparse
import getpass
import json
import os
import pathlib
import subprocess
import sys
from datetime import datetime, timezone

import requests

HOST = "https://gea.esac.esa.int"
OUT = pathlib.Path.home() / "r1-gaia-data" / ".gaia_session.json"


def login(session, server, user, pwd):
    r = session.post(f"{HOST}/{server}/login", data={"username": user, "password": pwd}, timeout=120)
    if r.status_code != 200:
        sys.exit(f"{server} login failed: HTTP {r.status_code} {r.reason}. Check the username and password.")
    cookies = {c.name: c.value for c in session.cookies if c.domain.endswith("esac.esa.int") and c.path.startswith(f"/{server}")}
    if not cookies:
        cookies = {c.name: c.value for c in session.cookies if c.domain.endswith("esac.esa.int")}
    if not cookies:
        sys.exit(f"{server} login returned no session cookie")
    return "; ".join(f"{k}={v}" for k, v in cookies.items())


def dialog_password(user):
    script = (f'text returned of (display dialog "Gaia archive (ESA Cosmos) password for {user}:" '
              'default answer "" with hidden answer with title "R1 Gaia login" '
              'buttons {"Cancel", "Log in"} default button "Log in" giving up after 300)')
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        sys.exit("No password entered (dialog cancelled or timed out).")
    return r.stdout.rstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="username (otherwise asked for)")
    ap.add_argument("--dialog", action="store_true",
                    help="ask for the password in a macOS pop-up instead of the terminal (works without a terminal)")
    a = ap.parse_args()
    user = a.user or input("ESA Cosmos username: ").strip()
    pwd = dialog_password(user) if a.dialog else getpass.getpass("Password (hidden): ")
    tap = login(requests.Session(), "tap-server", user, pwd)
    data = login(requests.Session(), "data-server", user, pwd)
    del pwd
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUT.with_suffix(".tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump({"user": user, "tap_cookie": tap, "data_cookie": data,
                   "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, fh)
    os.replace(OUT.with_suffix(".tmp"), OUT)
    os.chmod(OUT, 0o600)
    print(f"Logged in as {user}. Session cookies saved to {OUT} (owner-only). No password was stored.")


if __name__ == "__main__":
    main()
