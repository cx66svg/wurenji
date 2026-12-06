"""Compare the platform worker result with a direct run.py CLI run.

Uses the input directory of the latest succeeded single-image search, reruns the
untouched CLI with the same fixed parameters, and compares ranking / grounding
image_id / bbox / score with the stored web result.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

BASE = "http://127.0.0.1:8200"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")
PLATFORM = Path(r"D:\AI_Management\work\qiyuan-uav\platform")
sys.path.insert(0, str(PLATFORM))
from app import config  # noqa: E402


def login():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    response = session.post(f"{BASE}/api/auth/login",
                            json={"username": username, "password": password},
                            timeout=20)
    response.raise_for_status()
    return session


def main():
    session = login()
    history = session.get(f"{BASE}/api/history?page=1&size=40", timeout=30).json()
    job = None
    search = None
    for row in history["searches"]:
        if row["status"] != "succeeded" or row["gallery_id"] != "gv-001":
            continue
        candidate = session.get(f"{BASE}/api/jobs/{row['job_id']}", timeout=30).json()
        if candidate["kind"] == "single" and candidate["items"]:
            job = candidate
            search = row
            break
    if job is None:
        print("no succeeded single-image search on gv-001")
        sys.exit(1)
    item = job["items"][0]
    input_dir = DATA / "jobs" / job["id"] / "input"
    output_dir = DATA / "reports" / "cli_compare" / job["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "pred.json"

    command = [sys.executable, str(config.ENGINE_RUN_PY),
               "--input", str(input_dir), "--output", str(output)]
    for key, value in config.ENGINE_PARAMS.items():
        command += [f"--{key.replace('_', '-')}", str(value)]
    started = time.perf_counter()
    proc = subprocess.Popen(command, cwd=str(config.REPO_ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    peak = 0
    handle = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            peak = max(peak, handle.memory_info().rss)
        except psutil.Error:
            break
        time.sleep(0.05)
    stdout, _ = proc.communicate()
    wall = time.perf_counter() - started
    (output_dir / "cli.log").write_text("COMMAND: " + " ".join(command) +
                                        "\n\n" + stdout, encoding="utf-8")
    predictions = json.loads(output.read_text(encoding="utf-8"))
    retrieval = next(row for row in predictions
                     if row["type"] == "retrieval" and row["query_id"] == 1)
    grounding = next(row for row in predictions
                     if row["type"] == "grounding" and row["query_id"] == 1)

    web_score = item["score"]
    cli_score = float(grounding["score"])
    checks = {
        "ranking_equal": retrieval["ranking"] == item["ranking"],
        "image_id_equal": grounding["image_id"] == item["image_id"],
        "bbox_equal": grounding["bbox"] == item["bbox"],
        "score_equal_within_1e-9": abs(cli_score - web_score) <= 1e-9,
    }
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "job_id": job["id"],
        "search_id": search["id"],
        "query_name": search["query_name"],
        "gallery_id": job["gallery_id"],
        "engine_params": config.ENGINE_PARAMS,
        "python": sys.executable,
        "run_py": str(config.ENGINE_RUN_PY),
        "cli": {"wall_seconds": round(wall, 2),
                "peak_rss_mb": round(peak / 1024 / 1024, 1),
                "ranking": retrieval["ranking"],
                "image_id": grounding["image_id"],
                "bbox": grounding["bbox"],
                "score": cli_score},
        "web": {"ranking": item["ranking"], "image_id": item["image_id"],
                "bbox": item["bbox"], "score": web_score,
                "elapsed_ms": item["elapsed_ms"]},
        "checks": checks,
        "all_pass": all(checks.values()),
        "cli_log": str(output_dir / "cli.log"),
    }
    out = DATA / "reports" / "cli_web_compare.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if not report["all_pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
