"""Trigger the real val evaluation through the platform API and wait for it."""

import json
import re
import sys
import time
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
    created = session.post(f"{BASE}/api/accuracy/run", json={}, headers=headers,
                           timeout=20)
    if created.status_code != 200:
        print("submit failed:", created.status_code, created.text[:400])
        sys.exit(1)
    job_id = created.json()["job_id"]
    print("evaluation job:", job_id)
    started = time.time()
    while time.time() - started < 900:
        job = session.get(f"{BASE}/api/jobs/{job_id}", timeout=20).json()
        print(f"  {job['status']} {job['done']}/{job['total']}", flush=True)
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(2)
    accuracy = session.get(f"{BASE}/api/accuracy", timeout=20).json()
    print(json.dumps(accuracy, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
