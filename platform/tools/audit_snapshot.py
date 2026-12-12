import os
"""Read-only audit snapshot for the 启元 platform.

Prints current database counts, data directory sizes, screenshots, backups and
service health. Changes nothing; safe to run while the platform is serving.
"""

import json
import sqlite3
import subprocess
from pathlib import Path

import requests

DATA = Path(r"D:\AI_Management\data\qiyuan-uav")
REPO = Path(r"D:\AI_Management\work\qiyuan-uav")


def dir_size(path):
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def health(url):
    try:
        response = requests.get(url, timeout=10)
        return {"http_status": response.status_code, **response.json()}
    except Exception as error:
        return {"status": "unreachable", "error": str(error)}


def main():
    conn = sqlite3.connect(DATA / "db" / "qiyuan.db")
    conn.row_factory = sqlite3.Row

    def rows(sql):
        return [dict(row) for row in conn.execute(sql)]

    snapshot = {
        "galleries": rows("SELECT gallery_id, version, status, image_count, "
                          "visibility FROM gallery_versions ORDER BY gallery_id"),
        "images": rows("SELECT gallery_id, COUNT(*) AS n FROM images "
                       "GROUP BY gallery_id"),
        "searches": rows("SELECT gallery_id, status, COUNT(*) AS n FROM searches "
                         "GROUP BY gallery_id, status"),
        "jobs": rows("SELECT kind, status, COUNT(*) AS n FROM jobs "
                     "GROUP BY kind, status"),
        "failed_jobs": rows("SELECT id, kind, status, error, created_at FROM jobs "
                            "WHERE status NOT IN ('succeeded') ORDER BY created_at"),
        "reviews": rows("SELECT review_status, COUNT(*) AS n FROM searches "
                        "GROUP BY review_status"),
        "events": rows("SELECT COUNT(*) AS n FROM events")[0]["n"],
        "data_dirs_mb": {name: round(dir_size(DATA / name) / 1024 / 1024, 1)
                         for name in ("gallery", "queries", "jobs", "reports",
                                      "backups", "tmp", "logs")},
        "screenshots": {},
        "backups": [{"name": item.name, "bytes": item.stat().st_size}
                    for item in sorted((DATA / "backups").glob("*.zip"))],
        "health_local": health("http://127.0.0.1:8200/api/health"),
        "health_public": health(os.environ.get("BASE_URL","http://127.0.0.1:8200")+"/api/health"),
        "git": subprocess.run(["git", "log", "--oneline", "-3"], cwd=REPO,
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace").stdout.strip().splitlines(),
        "git_status": subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                                     capture_output=True, text=True, encoding="utf-8",
                                     errors="replace").stdout.strip(),
    }
    shots = DATA / "reports" / "screenshots"
    if shots.exists():
        for folder in sorted(shots.iterdir()):
            if folder.is_dir():
                snapshot["screenshots"][folder.name] = len(
                    [item for item in folder.iterdir() if item.suffix == ".png"])
    conn.close()
    out = DATA / "reports" / "audit_snapshot.json"
    out.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(json.dumps(snapshot, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
