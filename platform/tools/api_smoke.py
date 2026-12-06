"""End-to-end API smoke test: login -> single search -> poll -> compare label."""

import json
import re
import sys
import time
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8200"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")


def password():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    secret = re.search(r"口令:\s*(\S+)", text).group(1)
    return username, secret


def main():
    username, secret = password()
    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": secret}, timeout=20)
    login.raise_for_status()
    csrf = login.json()["csrf"]
    print("login ok:", login.json()["user"])
    headers = {"X-CSRF-Token": csrf, "X-Requested-With": "smoke"}

    dashboard = session.get(f"{BASE}/api/dashboard", timeout=20).json()
    print("dashboard counts:", dashboard["counts"])
    versions = session.get(f"{BASE}/api/gallery/versions", timeout=20).json()["versions"]
    print("versions:", [(v["gallery_id"], v["visibility"], v["image_count"]) for v in versions])

    patch = DATA / "queries" / "qs-val77" / "patches" / "20260115145214_VIS_0.png"
    labels = json.loads((DATA / "queries" / "qs-val77" / "labels.json").read_text(encoding="utf-8"))
    label = next(row for row in labels.values() if row["patch"] == patch.name)
    started = time.time()
    response = session.post(
        f"{BASE}/api/search",
        files={"file": (patch.name, patch.read_bytes(), "image/png")},
        data={"gallery_id": "gv-001"}, headers=headers, timeout=30)
    if response.status_code != 200:
        print("search submit failed:", response.status_code, response.text[:500])
        sys.exit(1)
    created = response.json()
    print("job:", created["job_id"], "search:", created["search_id"])

    job = None
    for _ in range(240):
        job = session.get(f"{BASE}/api/jobs/{created['job_id']}", timeout=20).json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.5)
    elapsed = time.time() - started
    item = (job.get("items") or [{}])[0]
    print(f"job status={job['status']} elapsed={elapsed:.2f}s")
    print("ranking:", item.get("ranking"))
    print("grounding image:", item.get("image_id"), "score:", item.get("score"),
          "bbox:", item.get("bbox"), "degraded:", item.get("degraded"),
          "engine_ms:", item.get("elapsed_ms"))
    print("label image:", label["image_id"], "label bbox:", label["bbox"])
    ok = (item.get("image_id") == label["image_id"]
          and item.get("bbox") and item["bbox"][:2] == label["bbox"][:2])
    print("MATCH_LABEL:", ok)
    detail = session.get(f"{BASE}/api/history/{created['search_id']}", timeout=20).json()
    print("history status:", detail["status"], "candidates:",
          [(c["rank"], c["image_id"]) for c in detail["candidates"]])
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
