"""Preview smoke test for gallery import and account management."""

import io
import json
import re
import sys
import zipfile
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")


def login(username, password):
    session = requests.Session()
    response = session.post(f"{BASE}/api/auth/login",
                            json={"username": username, "password": password},
                            timeout=20)
    response.raise_for_status()
    return session, response.json()["csrf"]


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    admin = re.search(r"用户名:\s*(\S+)", text).group(1)
    admin_password = re.search(r"口令:\s*(\S+)", text).group(1)
    session, csrf = login(admin, admin_password)
    headers = {"X-CSRF-Token": csrf}

    users = session.get(f"{BASE}/api/users", timeout=20).json()["users"]
    print("users:", [(row["username"], row["role"], row["is_active"]) for row in users])

    operator_name = "op_preview"
    if not any(row["username"] == operator_name for row in users):
        created = session.post(f"{BASE}/api/users", headers=headers, timeout=20, json={
            "username": operator_name, "display_name": "预览操作员",
            "role": "operator", "password": "Preview-12345"})
        print("create operator:", created.status_code, created.text[:200])
    operator, operator_csrf = login(operator_name, "Preview-12345")
    print("operator gallery:", operator.get(f"{BASE}/api/gallery/versions", timeout=20).status_code)
    print("operator system (expect 403):", operator.get(f"{BASE}/api/system", timeout=20).status_code)
    print("operator users (expect 403):", operator.get(f"{BASE}/api/users", timeout=20).status_code)

    gallery_id = "gv-test-01"
    versions = session.get(f"{BASE}/api/gallery/versions", timeout=20).json()["versions"]
    if not any(row["gallery_id"] == gallery_id for row in versions):
        source = DATA / "gallery" / "gv-syn-001" / "images"
        names = sorted(source.iterdir())[:6]
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in names:
                archive.write(path, arcname=path.name)
        imported = session.post(
            f"{BASE}/api/gallery/import",
            files={"file": ("import6.zip", buffer.getvalue(), "application/zip")},
            data={"gallery_id": gallery_id, "note": "预览导入测试",
                  "visibility": "private"}, headers=headers, timeout=120)
        print("import:", imported.status_code, imported.text[:300])
    versions = session.get(f"{BASE}/api/gallery/versions", timeout=20).json()["versions"]
    print("versions:", [(row["gallery_id"], row["image_count"], row["visibility"])
                        for row in versions])
    gallery = session.get(f"{BASE}/api/gallery?gallery_id={gallery_id}&size=5",
                          timeout=20).json()
    print("imported gallery:", gallery["total"], gallery["gallery"]["status"],
          [row["file_name"] for row in gallery["images"][:2]])

    # Regression: a real single search still works after the changes.
    patch = DATA / "queries" / "qs-val77" / "patches" / "20260115145214_VIS_0.png"
    search = session.post(
        f"{BASE}/api/search",
        files={"file": (patch.name, patch.read_bytes(), "image/png")},
        data={"gallery_id": "gv-001"}, headers=headers, timeout=30)
    print("search submit:", search.status_code)
    if search.status_code != 200:
        sys.exit(1)
    job_id = search.json()["job_id"]
    job = None
    for _ in range(120):
        job = session.get(f"{BASE}/api/jobs/{job_id}", timeout=20).json()
        if job["status"] not in ("queued", "running"):
            break
        import time
        time.sleep(0.5)
    item = job["items"][0]
    print("search result:", job["status"], item["image_id"], item["score"], item["bbox"])


if __name__ == "__main__":
    main()
