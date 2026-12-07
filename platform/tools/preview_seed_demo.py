"""Reset the preview demo records and create a clean, real, varied dataset.

Keeps users and galleries; clears searches/jobs/events; then runs real single,
batch and accuracy jobs through the API and sets two review decisions.
"""

import io
import json
import re
import shutil
import sqlite3
import time
import zipfile
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
QUERIES = DATA / "queries" / "qs-val77" / "queries.json"


def login():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    response = session.post(f"{BASE}/api/auth/login",
                            json={"username": username, "password": password}, timeout=20)
    response.raise_for_status()
    return session, response.json()["csrf"]


def wait_job(session, job_id, timeout=300):
    started = time.time()
    while time.time() - started < timeout:
        job = session.get(f"{BASE}/api/jobs/{job_id}", timeout=30).json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.5)
    raise TimeoutError(job_id)


def main():
    session, csrf = login()
    headers = {"X-CSRF-Token": csrf}

    conn = sqlite3.connect(DATA / "db" / "qiyuan.db")
    conn.execute("DELETE FROM searches")
    conn.execute("DELETE FROM job_items")
    conn.execute("DELETE FROM jobs")
    conn.execute("DELETE FROM events")
    conn.commit()
    conn.close()
    for child in (DATA / "jobs").iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)

    queries = json.loads(QUERIES.read_text(encoding="utf-8"))["queries"]
    by_id = {row["query_id"]: row for row in queries}

    singles = []
    for query_id in (21, 22, 23):
        row = by_id[query_id]
        patch = DATA / "queries" / "qs-val77" / "patches" / row["patch"]
        response = session.post(
            f"{BASE}/api/search",
            files={"file": (row["patch"], patch.read_bytes(), "image/png")},
            data={"gallery_id": "gv-001"}, headers=headers, timeout=30)
        response.raise_for_status()
        created = response.json()
        job = wait_job(session, created["job_id"])
        print("single", query_id, job["status"], job["items"][0]["image_id"],
              job["items"][0]["bbox"])
        singles.append(created["search_id"])

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for query_id in range(1, 11):
            row = by_id[query_id]
            patch = DATA / "queries" / "qs-val77" / "patches" / row["patch"]
            archive.write(patch, arcname=row["patch"])
    response = session.post(
        f"{BASE}/api/jobs/batch",
        files={"file": ("batch10.zip", buffer.getvalue(), "application/zip")},
        data={"gallery_id": "gv-001"}, headers=headers, timeout=60)
    response.raise_for_status()
    batch_id = response.json()["job_id"]
    batch = wait_job(session, batch_id)
    print("batch", batch["status"], batch["done"], batch["failed"])
    batch_search_ids = [item["search_id"] for item in batch["items"] if item["search_id"]]

    response = session.post(f"{BASE}/api/accuracy/run", headers=headers, json={}, timeout=20)
    response.raise_for_status()
    eval_job = wait_job(session, response.json()["job_id"], timeout=600)
    print("eval", eval_job["status"])

    if singles:
        session.post(f"{BASE}/api/history/{singles[0]}/review", headers=headers,
                     json={"status": "confirmed", "note": "来源图与定位框一致，确认。"},
                     timeout=20)
    if len(batch_search_ids) > 2:
        session.post(f"{BASE}/api/history/{batch_search_ids[2]}/review", headers=headers,
                     json={"status": "doubt", "note": "边界贴近道路，待人工复核。"},
                     timeout=20)

    history = session.get(f"{BASE}/api/history?page=1&size=200", timeout=20).json()
    print("searches", history["total"])
    print("accuracy", session.get(f"{BASE}/api/accuracy", timeout=20).json()["status"])


if __name__ == "__main__":
    main()
