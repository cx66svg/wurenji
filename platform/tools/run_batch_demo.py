"""Upload 10 real val query patches as a batch job and wait for completion."""

import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8200"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    response = session.post(f"{BASE}/api/auth/login",
                            json={"username": username, "password": password}, timeout=20)
    response.raise_for_status()
    headers = {"X-CSRF-Token": response.json()["csrf"]}

    queries = json.loads((DATA / "queries" / "qs-val77" / "queries.json")
                         .read_text(encoding="utf-8"))["queries"][:10]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for row in queries:
            path = DATA / "queries" / "qs-val77" / "patches" / row["patch"]
            archive.write(path, arcname=row["patch"])
    started = time.time()
    created = session.post(f"{BASE}/api/jobs/batch",
                           files={"file": ("batch10.zip", buffer.getvalue(),
                                           "application/zip")},
                           data={"gallery_id": "gv-001"}, headers=headers,
                           timeout=60)
    if created.status_code != 200:
        print("submit failed:", created.status_code, created.text[:800])
        sys.exit(1)
    job_id = created.json()["job_id"]
    print("batch job:", job_id, "total:", created.json()["total"])
    job = None
    while time.time() - started < 600:
        job = session.get(f"{BASE}/api/jobs/{job_id}", timeout=30).json()
        print(f"  {job['status']} {job['done']}/{job['total']} failed={job['failed']}",
              flush=True)
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(2)
    print("elapsed", round(time.time() - started, 2), "s")
    for item in job["items"]:
        print(item["seq"], item["name"], item["status"], item["image_id"],
              item["score"], item["bbox"], item["error"])
    succeeded = sum(1 for item in job["items"] if item["status"] == "succeeded")
    print("RESULT", job["status"], f"{succeeded}/{job['total']}")
    if succeeded != 10:
        sys.exit(2)


if __name__ == "__main__":
    main()
