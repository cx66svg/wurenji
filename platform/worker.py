"""Independent inference worker for 图溯无人机航拍影像检索与区域定位平台 V1.0.

Polls the SQLite job queue, builds an isolated input directory, invokes the
untouched run.py through a fixed command template, parses pred.json and writes
the real results back. No user-supplied command or path ever reaches the shell.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

PLATFORM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PLATFORM_DIR))

from app import config, db  # noqa: E402

try:
    import psutil
except ImportError:
    psutil = None

STATUS_FILE = config.LOG_DIR / "worker_status.json"
POLL_SECONDS = 0.8


def write_status(state, job_id=None, detail=""):
    config.ensure_dirs()
    payload = {"state": state, "job_id": job_id, "detail": detail,
               "pid": os.getpid(), "updated_at": db.now()}
    temp = STATUS_FILE.with_name(STATUS_FILE.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
    temp.replace(STATUS_FILE)


def retry_locked(operation, attempts=6):
    """Retry short SQLite write blocks without losing the job result."""
    for attempt in range(attempts):
        try:
            return operation()
        except sqlite3.OperationalError as error:
            if "locked" not in str(error).lower() or attempt == attempts - 1:
                raise
            time.sleep(0.8 * (attempt + 1))


def claim_job():
    with db.db() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if not row:
            return None
        changed = conn.execute(
            "UPDATE jobs SET status='running', started_at=? "
            "WHERE id=? AND status='queued'", (db.now(), row["id"]))
        if changed.rowcount != 1:
            return None
        return dict(row)


def gallery_images(gallery_id):
    with db.db() as conn:
        rows = conn.execute(
            "SELECT * FROM images WHERE gallery_id=? ORDER BY image_id",
            (gallery_id,)).fetchall()
    return [dict(row) for row in rows]


def prepare_input(job, items):
    work = config.JOB_DIR / job["id"]
    input_dir = work / "input"
    images_dir = input_dir / "images"
    patches_dir = input_dir / "patches"
    for path in (images_dir, patches_dir, work / "output"):
        path.mkdir(parents=True, exist_ok=True)

    images = gallery_images(job["gallery_id"])
    if not images:
        raise RuntimeError("图库没有可用影像")
    info = []
    for row in images:
        source = Path(row["original_path"])
        target = images_dir / row["file_name"]
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        info.append({"image_id": row["image_id"], "file_name": row["file_name"],
                     "width": row["width"], "height": row["height"]})
    (input_dir / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    queries = []
    for item in items:
        source = Path(item["patch_path"])
        if not source.is_file():
            raise RuntimeError(f"查询图不存在: {item['original_name']}")
        suffix = source.suffix.lower() if source.suffix.lower() in (
            ".png", ".jpg", ".jpeg", ".bmp") else ".png"
        name = f"q{item['seq']:03d}{suffix}"
        target = patches_dir / name
        if not target.exists():
            shutil.copy2(source, target)
        queries.append({"query_id": item["seq"], "type": "grounding",
                        "image_patch": f"patches/{name}"})
    (input_dir / "queries.json").write_text(
        json.dumps(queries, ensure_ascii=False, indent=1), encoding="utf-8")
    return input_dir, work / "output" / "pred.json", work


def engine_command(input_dir, output_path):
    command = [sys.executable, str(config.ENGINE_RUN_PY),
               "--input", str(input_dir), "--output", str(output_path)]
    for key, value in config.ENGINE_PARAMS.items():
        command += [f"--{key.replace('_', '-')}", str(value)]
    return command


def run_engine(input_dir, output_path, log_path):
    command = engine_command(input_dir, output_path)
    started = time.perf_counter()
    peak_rss = 0
    process = subprocess.Popen(
        command, cwd=str(config.REPO_ROOT), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if psutil is not None:
        try:
            handle = psutil.Process(process.pid)
            while process.poll() is None:
                try:
                    peak_rss = max(peak_rss, handle.memory_info().rss)
                except psutil.Error:
                    break
                time.sleep(0.1)
        except psutil.Error:
            pass
    output, _ = process.communicate(timeout=config.ENGINE_TIMEOUT_SECONDS)
    elapsed = time.perf_counter() - started
    log_path.write_text(
        "COMMAND: " + " ".join(command) + "\n\n" + (output or "") +
        f"\n[worker] exit={process.returncode} wall={elapsed:.2f}s "
        f"peak_rss={peak_rss / 1024 / 1024:.1f}MB\n", encoding="utf-8")
    return process.returncode, elapsed, peak_rss, output or ""


def parse_predictions(pred_path):
    rows = json.loads(pred_path.read_text(encoding="utf-8"))
    retrieval, grounding = {}, {}
    for row in rows:
        if row.get("type") == "retrieval":
            retrieval[row["query_id"]] = row
        elif row.get("type") == "grounding":
            grounding[row["query_id"]] = row
    return retrieval, grounding


def result_bounds(grounding):
    bbox = grounding.get("bbox") if grounding else None
    if not (isinstance(bbox, list) and len(bbox) == 4):
        return None
    return [int(value) for value in bbox]


def finish_job(job_id, status, error=None):
    with db.db() as conn:
        conn.execute(
            "UPDATE jobs SET status=?, finished_at=?, error=? WHERE id=?",
            (status, db.now(), error, job_id))


def process_inference(job):
    with db.db() as conn:
        items = [dict(row) for row in conn.execute(
            "SELECT * FROM job_items WHERE job_id=? ORDER BY seq", (job["id"],))]
        conn.execute("UPDATE job_items SET status='running' WHERE job_id=?",
                     (job["id"],))
        conn.execute(
            "UPDATE searches SET status='running' WHERE job_id=?", (job["id"],))
    if not items:
        finish_job(job["id"], "failed", "任务没有查询项")
        return
    write_status("preparing", job["id"], f"{len(items)} 条查询")
    input_dir, pred_path, work = prepare_input(job, items)
    write_status("running", job["id"], "引擎执行中")
    try:
        code, elapsed, peak_rss, output = run_engine(
            input_dir, pred_path, work / "engine.log")
    except subprocess.TimeoutExpired:
        finish_job(job["id"], "failed", "引擎执行超时")
        fail_items(job, items, "引擎执行超时")
        return
    if not pred_path.is_file():
        finish_job(job["id"], "failed", f"引擎未写出 pred.json (exit={code})")
        fail_items(job, items, "引擎未写出 pred.json")
        return
    try:
        retrieval, grounding = parse_predictions(pred_path)
    except Exception as error:
        finish_job(job["id"], "failed", f"pred.json 解析失败: {error}")
        fail_items(job, items, "pred.json 解析失败")
        return

    gallery_ids = {row["image_id"] for row in gallery_images(job["gallery_id"])}
    succeeded = failed = 0
    per_item_elapsed = int(elapsed * 1000) if len(items) == 1 else None
    with db.db() as conn:
        for item in items:
            seq = item["seq"]
            got = retrieval.get(seq)
            box = grounding.get(seq)
            if not got or not box or not got.get("ranking"):
                failed += 1
                conn.execute(
                    "UPDATE job_items SET status='failed', error=? WHERE id=?",
                    ("引擎未返回该查询结果", item["id"]))
                if item["search_id"]:
                    conn.execute(
                        "UPDATE searches SET status='failed', error=?, finished_at=? "
                        "WHERE id=?", ("引擎未返回该查询结果", db.now(),
                                       item["search_id"]))
                continue
            ranking = [int(x) for x in got["ranking"]]
            image_id = int(box["image_id"])
            bbox = result_bounds(box)
            score = float(box.get("score", 0.0))
            degraded = int(score == 0.0 and bbox == [0, 0, 128, 128])
            ok = image_id in gallery_ids and bbox is not None
            if not ok:
                failed += 1
                conn.execute(
                    "UPDATE job_items SET status='failed', image_id=?, ranking=?, "
                    "score=?, bbox=?, degraded=?, elapsed_ms=?, error=? WHERE id=?",
                    (image_id, json.dumps(ranking), score,
                     json.dumps(bbox) if bbox else None, degraded,
                     per_item_elapsed, "引擎返回的图号不在图库中", item["id"]))
                if item["search_id"]:
                    conn.execute(
                        "UPDATE searches SET status='failed', error=?, finished_at=? "
                        "WHERE id=?", ("引擎返回的图号不在图库中", db.now(),
                                       item["search_id"]))
                continue
            succeeded += 1
            conn.execute(
                "UPDATE job_items SET status='succeeded', image_id=?, ranking=?, "
                "score=?, bbox=?, degraded=?, elapsed_ms=?, error=NULL WHERE id=?",
                (image_id, json.dumps(ranking), score, json.dumps(bbox),
                 degraded, per_item_elapsed, item["id"]))
            if item["search_id"]:
                conn.execute(
                    "UPDATE searches SET status='succeeded', image_id=?, score=?, "
                    "bbox=?, ranking=?, degraded=?, elapsed_ms=?, finished_at=? "
                    "WHERE id=?",
                    (image_id, score, json.dumps(bbox), json.dumps(ranking),
                     degraded, per_item_elapsed, db.now(), item["search_id"]))
    status = "succeeded" if failed == 0 else ("failed" if succeeded == 0 else "partial")
    with db.db() as conn:
        conn.execute(
            "UPDATE jobs SET status=?, done=?, failed=?, finished_at=?, error=? "
            "WHERE id=?", (status, succeeded + failed, failed, db.now(),
                           None if failed == 0 else f"{failed} 条失败", job["id"]))
        db.log_event("job_finished", None,
                     f"job={job['id']} status={status} ok={succeeded} fail={failed} "
                     f"wall={elapsed:.2f}s", conn=conn)
    write_status("idle", None, f"{job['id']} {status}")


def fail_items(job, items, reason):
    with db.db() as conn:
        for item in items:
            conn.execute("UPDATE job_items SET status='failed', error=? WHERE id=?",
                         (reason, item["id"]))
            if item["search_id"]:
                conn.execute(
                    "UPDATE searches SET status='failed', error=?, finished_at=? "
                    "WHERE id=?", (reason, db.now(), item["search_id"]))
        conn.execute("UPDATE jobs SET done=?, failed=?, error=? WHERE id=?",
                     (len(items), len(items), reason, job["id"]))


def process_evaluation(job):
    archive = Path(os.environ.get(
        "QIYUAN_VAL_ARCHIVE", r"D:\ceris\Downloads\qiyuan_patch_train_v1.zip"))
    output = config.REPORT_DIR / "accuracy_val77.json"
    command = [sys.executable, str(config.REPO_ROOT / "validate.py"),
               str(archive), "--output", str(output)]
    write_status("evaluating", job["id"], "val 77/296 评测")
    log_path = config.JOB_DIR / job["id"] / "eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if not archive.is_file():
        finish_job(job["id"], "failed", "评测数据包不存在")
        return
    result = subprocess.run(command, cwd=str(config.REPO_ROOT),
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=1800)
    elapsed = time.perf_counter() - started
    log_path.write_text("COMMAND: " + " ".join(command) + "\n\n" +
                        result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode != 0 or not output.is_file():
        finish_job(job["id"], "failed", f"评测脚本失败 exit={result.returncode}")
        return
    metrics = json.loads(output.read_text(encoding="utf-8"))
    payload = {
        "status": "completed",
        "dataset": "训练集验证子集：77 图库 / 296 查询",
        "gallery": "val 77（与平台演示图库 gv-001 相同来源）",
        "archive": archive.name,
        "seconds": round(elapsed, 2),
        "protocol": "validate.py：R@1/R@5；定位按两框中心不变、边长放大 3 倍计算 IoU",
        "metrics": metrics,
        "finished_at": db.now(),
    }
    (config.REPORT_DIR / "accuracy_latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    def commit_evaluation():
        with db.db() as conn:
            conn.execute("UPDATE jobs SET status='succeeded', done=1, finished_at=? "
                         "WHERE id=?", (db.now(), job["id"]))
            db.log_event("evaluation_finished", None,
                         f"job={job['id']} seconds={elapsed:.1f}", conn=conn)

    retry_locked(commit_evaluation)
    write_status("idle", None, "评测完成")


def process(job):
    try:
        if job["kind"] == "evaluation":
            process_evaluation(job)
        else:
            process_inference(job)
    except Exception as error:
        traceback.print_exc()
        finish_job(job["id"], "failed", f"worker 异常: {error}")
        write_status("error", job["id"], str(error))


def recover_stale():
    with db.db() as conn:
        rows = conn.execute("SELECT id FROM jobs WHERE status='running'").fetchall()
        for row in rows:
            conn.execute(
                "UPDATE jobs SET status='interrupted', finished_at=?, error=? "
                "WHERE id=?", (db.now(), "Worker 重启，任务中断", row["id"]))
            conn.execute(
                "UPDATE job_items SET status='interrupted', error=? WHERE job_id=?",
                ("Worker 重启，任务中断", row["id"]))
            conn.execute(
                "UPDATE searches SET status='interrupted', error=?, finished_at=? "
                "WHERE job_id=?", ("Worker 重启，任务中断", db.now(), row["id"]))


def main():
    config.ensure_dirs()
    recover_stale()
    write_status("idle", None, "worker started")
    print(f"[worker] started pid={os.getpid()} data={config.DATA_ROOT}", flush=True)
    while True:
        try:
            job = claim_job()
            if not job:
                write_status("idle", None, "waiting")
                time.sleep(POLL_SECONDS)
                continue
            print(f"[worker] job {job['id']} kind={job['kind']}", flush=True)
            process(job)
        except KeyboardInterrupt:
            print("[worker] stopped", flush=True)
            write_status("stopped", None, "worker stopped")
            return
        except Exception:
            traceback.print_exc()
            time.sleep(2)


if __name__ == "__main__":
    main()
