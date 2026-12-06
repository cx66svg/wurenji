"""Import 60 synthetic images through the real gallery API (scale check)."""

import io
import re
import zipfile
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": password}, timeout=20)
    login.raise_for_status()
    headers = {"X-CSRF-Token": login.json()["csrf"]}
    source = DATA / "gallery" / "gv-syn-001" / "images"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.iterdir()):
            archive.write(path, arcname=path.name)
    response = session.post(
        f"{BASE}/api/gallery/import",
        files={"file": ("import60.zip", buffer.getvalue(), "application/zip")},
        data={"gallery_id": "gv-import-60", "note": "60 张导入验收",
              "visibility": "private"}, headers=headers, timeout=180)
    print("import60:", response.status_code, response.text[:300])
    versions = session.get(f"{BASE}/api/gallery/versions", timeout=20).json()["versions"]
    print("versions:", [(row["gallery_id"], row["image_count"]) for row in versions])


if __name__ == "__main__":
    main()
