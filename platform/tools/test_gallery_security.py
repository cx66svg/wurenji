"""Security checks for gallery import and account roles on the preview instance."""

import io
import json
import re
import zipfile
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
SOURCE = sorted((DATA / "gallery" / "gv-syn-001" / "images").iterdir())[:6]


def zip_bytes(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data, attrs in entries:
            info = zipfile.ZipInfo(name)
            if attrs is not None:
                info.external_attr = attrs
            archive.writestr(info, data)
    return buffer.getvalue()


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": password}, timeout=20)
    login.raise_for_status()
    csrf = login.json()["csrf"]
    headers = {"X-CSRF-Token": csrf}
    valid = [(path.name, path.read_bytes(), None) for path in SOURCE]
    cases = {
        "traversal": zip_bytes(valid + [("../evil.jpg", SOURCE[0].read_bytes(), None)]),
        "absolute": zip_bytes(valid + [("/evil.jpg", SOURCE[0].read_bytes(), None)]),
        "symlink": zip_bytes(valid + [("link.jpg", b"../outside.jpg", (0o120777 << 16))]),
        "non_image": zip_bytes(valid + [("notes.txt", b"hello", None)]),
        "duplicate_name": zip_bytes(valid + [(valid[0][0], valid[1][1], None)]),
        "duplicate_content": zip_bytes(valid + [("copy.jpg", valid[0][1], None)]),
        "too_few": zip_bytes(valid[:4]),
        "bad_image": zip_bytes(valid + [("bad.jpg", b"not an image", None)]),
    }
    before = {row["gallery_id"] for row in
              session.get(f"{BASE}/api/gallery/versions", timeout=20).json()["versions"]}
    for name, payload in cases.items():
        response = session.post(
            f"{BASE}/api/gallery/import",
            files={"file": (f"{name}.zip", payload, "application/zip")},
            data={"gallery_id": f"gv-sec-{name.replace('_', '-')}", "visibility": "private"},
            headers=headers, timeout=60)
        ok = response.status_code == 422
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {response.status_code} {response.text[:120]}")
    after = {row["gallery_id"] for row in
             session.get(f"{BASE}/api/gallery/versions", timeout=20).json()["versions"]}
    print("no gallery created:", before == after)

    users = session.get(f"{BASE}/api/users", timeout=20).json()["users"]
    admin = next(row for row in users if row["username"] == username)
    self_toggle = session.put(f"{BASE}/api/users/{admin['id']}/toggle",
                              headers=headers, timeout=20)
    print(f"[{'PASS' if self_toggle.status_code == 400 else 'FAIL'}] self toggle: {self_toggle.status_code}")
    duplicate = session.post(f"{BASE}/api/users", headers=headers, timeout=20, json={
        "username": username, "display_name": "dup", "role": "operator",
        "password": "Preview-12345"})
    print(f"[{'PASS' if duplicate.status_code == 409 else 'FAIL'}] duplicate user: {duplicate.status_code}")

    operator = next((row for row in users if row["username"] == "op_preview"), None)
    if operator:
        disabled = session.put(f"{BASE}/api/users/{operator['id']}/toggle",
                               headers=headers, timeout=20)
        blocked = requests.post(f"{BASE}/api/auth/login",
                                json={"username": "op_preview", "password": "Preview-12345"},
                                timeout=20)
        print(f"[{'PASS' if disabled.status_code == 200 and blocked.status_code == 401 else 'FAIL'}] disable operator: {disabled.status_code}/{blocked.status_code}")
        session.put(f"{BASE}/api/users/{operator['id']}/toggle", headers=headers, timeout=20)


if __name__ == "__main__":
    main()
