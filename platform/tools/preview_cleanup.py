"""Preview-only cleanup: remove test galleries and obvious security-test records."""

import shutil
import sqlite3
from pathlib import Path

DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
GALLERIES = ("gv-test-01", "gv-ui-01", "gv-ui-02", "gv-import-60")


def main():
    conn = sqlite3.connect(DATA / "db" / "qiyuan.db")
    conn.row_factory = sqlite3.Row
    for gallery_id in GALLERIES:
        path = DATA / "gallery" / gallery_id
        if path.exists():
            shutil.rmtree(path)
        conn.execute("DELETE FROM images WHERE gallery_id=?", (gallery_id,))
        conn.execute("DELETE FROM gallery_versions WHERE gallery_id=?", (gallery_id,))
        print("removed gallery", gallery_id)
    rows = conn.execute("SELECT id, job_id FROM searches WHERE query_name='=1+1.png'").fetchall()
    for row in rows:
        conn.execute("DELETE FROM searches WHERE id=?", (row["id"],))
        conn.execute("DELETE FROM job_items WHERE job_id=?", (row["job_id"],))
        conn.execute("DELETE FROM jobs WHERE id=?", (row["job_id"],))
    print("removed formula searches:", len(rows))
    conn.commit()
    print("remaining galleries:", [row["gallery_id"] for row in
                                   conn.execute("SELECT gallery_id FROM gallery_versions")])
    conn.close()


if __name__ == "__main__":
    main()
