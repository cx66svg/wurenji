"""Consistent SQLite + private data backup (no official archive, no public exposure).

Usage:
    python platform/tools/backup_data.py --data-root <dir> [--out <dir>]
"""

import argparse
import hashlib
import json
import shutil
import sqlite3
import time
import zipfile
from pathlib import Path

KEEP_JOB_FILES = ("engine.log", "eval.log")
JOB_META = ("info.json", "queries.json")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    data = args.data_root
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or (data / "backups")
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = out_dir / f"staging-{stamp}"
    staging.mkdir(parents=True, exist_ok=True)

    # Checkpoint WAL so the copied database is self-contained.
    db_path = data / "db" / "qiyuan.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    (staging / "db").mkdir()
    for name in ("qiyuan.db", "qiyuan.db-wal", "qiyuan.db-shm"):
        source = db_path.parent / name
        if source.exists() and source.stat().st_size:
            shutil.copy2(source, staging / "db" / name)

    for folder in ("gallery", "queries", "reports", "config"):
        source = data / folder
        if source.exists():
            shutil.copytree(source, staging / folder)

    jobs_source = data / "jobs"
    if jobs_source.exists():
        for job in jobs_source.iterdir():
            if not job.is_dir():
                continue
            target = staging / "jobs" / job.name
            output = job / "output"
            if output.exists():
                shutil.copytree(output, target / "output")
            for name in KEEP_JOB_FILES + JOB_META:
                source = job / name
                if source.is_file():
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target / name)

    manifest = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "data_root": str(data), "files": {}}
    for path in staging.rglob("*"):
        if path.is_file():
            manifest["files"][str(path.relative_to(staging))] = {
                "bytes": path.stat().st_size, "sha256": file_sha256(path)}
    (staging / "backup_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    archive_path = out_dir / f"qiyuan-uav-backup-{stamp}.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED,
                         allowZip64=True) as archive:
        for path in staging.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(staging))
    shutil.rmtree(staging)
    print(f"backup: {archive_path}")
    print(f"files: {len(manifest['files'])}, bytes: {archive_path.stat().st_size}")


if __name__ == "__main__":
    main()
