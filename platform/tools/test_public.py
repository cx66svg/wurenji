import os
"""Public deployment checks: auth, isolation of private gallery, real public search."""

import json
import re
import sys
import time
from pathlib import Path

import requests

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8200")
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    ok = True

    health = requests.get(f"{BASE}/api/health", timeout=30)
    print("health:", health.status_code, health.json())
    if health.json().get("images", 0) > 60:
        print("FAIL: public health exposes private image count")
        ok = False

    portal = requests.get(f"{BASE}/", timeout=30)
    print("portal:", portal.status_code, len(portal.text))
    if "启元" not in portal.text:
        print("FAIL: portal brand missing")
        ok = False

    unauth = requests.get(f"{BASE}/api/dashboard", timeout=30)
    print("unauth dashboard:", unauth.status_code)
    if unauth.status_code != 401:
        ok = False

    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": password}, timeout=30)
    if login.status_code != 200:
        print("FAIL login:", login.status_code, login.text[:300])
        sys.exit(1)
    csrf = login.json()["csrf"]
    headers = {"X-CSRF-Token": csrf}
    print("login:", login.status_code)
    cookie_header = login.headers.get("set-cookie", "").lower()
    if "secure" not in cookie_header:
        print("FAIL: public session cookie is not Secure")
        ok = False

    versions = session.get(f"{BASE}/api/gallery/versions", timeout=30).json()["versions"]
    ids = [row["gallery_id"] for row in versions]
    print("public versions:", [(row["gallery_id"], row["visibility"]) for row in versions])
    if "gv-001" in ids or "gv-syn-001" not in ids:
        print("FAIL: private gallery visible on public")
        ok = False

    private = session.get(f"{BASE}/api/gallery?gallery_id=gv-001", timeout=30)
    print("private gallery:", private.status_code)
    if private.status_code != 403:
        ok = False

    private_image = session.get(f"{BASE}/api/images/gv-001/1", timeout=30)
    print("private image:", private_image.status_code)
    if private_image.status_code != 403:
        ok = False

    history = session.get(f"{BASE}/api/history?page=1&size=20", timeout=30).json()
    print("public history total:", history["total"])
    if any(row["gallery_id"] == "gv-001" for row in history["searches"]):
        print("FAIL: private search records visible")
        ok = False

    for path in ("/api/system", "/api/logs?limit=5", "/api/accuracy"):
        blocked = session.get(f"{BASE}{path}", timeout=30)
        print(f"public {path}:", blocked.status_code)
        if blocked.status_code != 403:
            print(f"FAIL: {path} not blocked on public")
            ok = False

    # CSRF must be required for state-changing calls.
    no_csrf = session.post(f"{BASE}/api/search",
                           files={"file": ("x.png", b"not an image", "image/png")},
                           data={"gallery_id": "gv-syn-001"}, timeout=30)
    print("search without csrf:", no_csrf.status_code)
    if no_csrf.status_code != 403:
        print("FAIL: CSRF not enforced")
        ok = False

    # Real search on the public synthetic gallery.
    patch_name = "SYN_0001.png"
    patch = DATA / "queries" / "qs-syn-001" / "patches" / patch_name
    labels = json.loads((DATA / "queries" / "qs-syn-001" / "labels.json")
                        .read_text(encoding="utf-8"))
    created = session.post(f"{BASE}/api/search",
                           files={"file": (patch_name, patch.read_bytes(), "image/png")},
                           data={"gallery_id": "gv-syn-001"}, headers=headers,
                           timeout=60)
    if created.status_code != 200:
        print("FAIL public search submit:", created.status_code, created.text[:400])
        sys.exit(1)
    job_id = created.json()["job_id"]
    print("public search job:", job_id)
    job = None
    for _ in range(240):
        job = session.get(f"{BASE}/api/jobs/{job_id}", timeout=30).json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.5)
    item = job["items"][0]
    print("public result:", job["status"], item["image_id"], item["score"],
          item["bbox"])
    if job["status"] != "succeeded" or item["image_id"] != labels["1"]["image_id"]:
        print("FAIL: public search result mismatch")
        ok = False

    print("ALL_PASS" if ok else "HAS_FAILURES")
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
