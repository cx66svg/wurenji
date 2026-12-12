import os
"""Public post-deploy checks: exports, admin endpoints, and public-mode blocks."""

import re
from pathlib import Path

import requests

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8200")
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": password}, timeout=30)
    login.raise_for_status()
    headers = {"X-CSRF-Token": login.json()["csrf"]}

    for path in ("/api/users", "/api/logs?limit=5", "/api/system", "/api/accuracy"):
        response = session.get(f"{BASE}{path}", timeout=30)
        print(path, response.status_code)

    blocked = session.post(
        f"{BASE}/api/gallery/import",
        files={"file": ("x.zip", b"PK", "application/zip")},
        data={"gallery_id": "gv-public-block", "visibility": "private"},
        headers=headers, timeout=30)
    print("gallery import public:", blocked.status_code)

    csv = session.get(f"{BASE}/api/reports/searches.csv", timeout=60)
    print("csv:", csv.status_code, len(csv.content), csv.content[:3] == b"\xef\xbb\xbf")
    js = session.get(f"{BASE}/api/reports/searches.json", timeout=60)
    print("json:", js.status_code, js.json().get("count"))
    pdf = session.get(f"{BASE}/api/reports/searches.pdf", timeout=60)
    print("pdf:", pdf.status_code, pdf.content[:5], len(pdf.content))


if __name__ == "__main__":
    main()
