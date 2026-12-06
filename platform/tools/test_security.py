"""Security regression checks for upload validation, CSRF, auth and CSV safety."""

import io
import re
import sys
import zipfile
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8200"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")
PATCH = DATA / "queries" / "qs-val77" / "patches" / "20260115145214_VIS_0.png"


def evil_zip(mode):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        if mode == "traversal":
            archive.writestr("../evil.png", PATCH.read_bytes())
        elif mode == "absolute":
            archive.writestr("/evil.png", PATCH.read_bytes())
        elif mode == "symlink":
            info = zipfile.ZipInfo("link.png")
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, "../outside.png")
        elif mode == "bad":
            archive.writestr("note.png", b"not an image")
    return buffer.getvalue()


def main():
    results = []

    def check(name, condition, detail=""):
        results.append((name, bool(condition), detail))
        print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")

    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": password}, timeout=20)
    check("login", login.status_code == 200, login.status_code)
    csrf = login.json()["csrf"]
    headers = {"X-CSRF-Token": csrf}

    cookie_headers = login.headers.get("set-cookie", "").lower()
    check("cookie HttpOnly", "httponly" in cookie_headers)
    check("cookie SameSite", "samesite=lax" in cookie_headers)

    anonymous = requests.Session()
    check("unauth search", anonymous.post(
        f"{BASE}/api/search", files={"file": ("a.png", PATCH.read_bytes(), "image/png")},
        data={"gallery_id": "gv-001"}, timeout=20).status_code == 401)

    no_csrf = session.post(
        f"{BASE}/api/search", files={"file": ("a.png", PATCH.read_bytes(), "image/png")},
        data={"gallery_id": "gv-001"}, timeout=20)
    check("csrf required", no_csrf.status_code == 403, no_csrf.status_code)

    invalid = session.post(
        f"{BASE}/api/search", files={"file": ("a.png", b"plain text", "image/png")},
        data={"gallery_id": "gv-001"}, headers=headers, timeout=20)
    check("invalid image rejected", invalid.status_code == 422, invalid.status_code)

    for mode in ("traversal", "absolute", "symlink", "bad"):
        response = session.post(
            f"{BASE}/api/jobs/batch",
            files={"file": ("evil.zip", evil_zip(mode), "application/zip")},
            data={"gallery_id": "gv-001"}, headers=headers, timeout=30)
        check(f"zip {mode} rejected", response.status_code == 422, response.status_code)

    # Formula injection: filename beginning with "=" must be neutralised in CSV.
    formula = session.post(
        f"{BASE}/api/search",
        files={"file": ("=1+1.png", PATCH.read_bytes(), "image/png")},
        data={"gallery_id": "gv-001"}, headers=headers, timeout=30)
    check("formula upload accepted", formula.status_code == 200, formula.status_code)
    csv_response = session.get(f"{BASE}/api/reports/searches.csv", timeout=30)
    check("csv BOM", csv_response.content[:3] == b"\xef\xbb\xbf")
    check("csv formula neutralised", "'=1+1.png" in csv_response.text)

    # Login rate limiting with a nonexistent account (does not lock admin).
    limited = False
    for _ in range(10):
        attempt = requests.post(f"{BASE}/api/auth/login",
                                json={"username": "nobody", "password": "wrong"},
                                timeout=20)
        if attempt.status_code == 429:
            limited = True
            break
    check("login rate limit", limited)

    failed = [row for row in results if not row[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
