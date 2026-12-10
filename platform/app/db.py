"""SQLite access layer: schema, connections and small helpers."""

import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'operator')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_login_at TEXT,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS gallery_versions (
    gallery_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    image_count INTEGER NOT NULL,
    manifest_path TEXT NOT NULL,
    visibility TEXT NOT NULL DEFAULT 'private',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    gallery_id TEXT NOT NULL,
    image_id INTEGER NOT NULL,
    file_name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    thumb_path TEXT NOT NULL,
    original_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (gallery_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_images_gallery ON images (gallery_id, image_id);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    gallery_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('single', 'batch', 'evaluation')),
    status TEXT NOT NULL,
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    error TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id)
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status, created_at);

CREATE TABLE IF NOT EXISTS job_items (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    query_id INTEGER NOT NULL,
    patch_path TEXT NOT NULL,
    original_name TEXT NOT NULL,
    status TEXT NOT NULL,
    image_id INTEGER,
    score REAL,
    bbox TEXT,
    ranking TEXT,
    degraded INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER,
    error TEXT,
    search_id TEXT,
    FOREIGN KEY (job_id) REFERENCES jobs(id)
);
CREATE INDEX IF NOT EXISTS idx_items_job ON job_items (job_id, seq);

CREATE TABLE IF NOT EXISTS searches (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    gallery_id TEXT NOT NULL,
    query_patch TEXT NOT NULL,
    query_name TEXT NOT NULL,
    status TEXT NOT NULL,
    image_id INTEGER,
    score REAL,
    bbox TEXT,
    ranking TEXT,
    degraded INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    error TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',
    review_note TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT,
    reviewed_by INTEGER,
    review_revision INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_searches_created ON searches (created_at DESC);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user_id INTEGER,
    username TEXT,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    ip TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts DESC);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def db():
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_PATH, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    config.ensure_dirs()
    with db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        migrate(conn)
    sync_gallery_manifests()


def migrate(conn):
    """Add columns introduced after the first prototype database."""
    def columns(table):
        return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}

    if "visibility" not in columns("gallery_versions"):
        conn.execute("ALTER TABLE gallery_versions ADD COLUMN visibility TEXT "
                     "NOT NULL DEFAULT 'private'")
    user_columns = columns("users")
    if "deleted_at" not in user_columns:
        conn.execute("ALTER TABLE users ADD COLUMN deleted_at TEXT")
    search_columns = columns("searches")
    additions = {
        "review_status": "TEXT NOT NULL DEFAULT 'pending'",
        "review_note": "TEXT NOT NULL DEFAULT ''",
        "reviewed_at": "TEXT",
        "reviewed_by": "INTEGER",
        "review_revision": "INTEGER NOT NULL DEFAULT 0",
    }
    for name, definition in additions.items():
        if name not in search_columns:
            conn.execute(f"ALTER TABLE searches ADD COLUMN {name} {definition}")

    job_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone()
    if job_sql_row and "evaluation" not in (job_sql_row["sql"] or ""):
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.executescript("""
        CREATE TABLE jobs_new (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            gallery_id TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('single', 'batch', 'evaluation')),
            status TEXT NOT NULL,
            total INTEGER NOT NULL DEFAULT 0,
            done INTEGER NOT NULL DEFAULT 0,
            failed INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            error TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        INSERT INTO jobs_new SELECT id, user_id, gallery_id, kind, status, total,
            done, failed, created_at, started_at, finished_at, error FROM jobs;
        DROP TABLE jobs;
        ALTER TABLE jobs_new RENAME TO jobs;
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status, created_at);
        """)
        conn.execute("PRAGMA foreign_keys=ON")


def sync_gallery_manifests():
    """Register every ready gallery manifest found under the data root."""
    import json

    for manifest_path in sorted(config.GALLERY_DIR.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        images = manifest.get("images") or []
        if not images:
            continue
        gallery_id = manifest.get("gallery_id") or manifest_path.parent.name
        with db() as conn:
            conn.execute(
                """INSERT INTO gallery_versions
                   (gallery_id, version, status, image_count, manifest_path,
                    visibility, note, created_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(gallery_id) DO UPDATE SET
                     version=excluded.version, status=excluded.status,
                     image_count=excluded.image_count,
                     manifest_path=excluded.manifest_path,
                     visibility=excluded.visibility, note=excluded.note""",
                (gallery_id, int(manifest.get("version", 1)),
                 manifest.get("status", "ready"), len(images),
                 str(manifest_path), manifest.get("visibility", "private"),
                 manifest.get("note", ""), manifest.get("created_at", now())))
            for row in images:
                conn.execute(
                    """INSERT INTO images
                       (gallery_id, image_id, file_name, width, height, sha256,
                        thumb_path, original_path, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(gallery_id, image_id) DO UPDATE SET
                         file_name=excluded.file_name, width=excluded.width,
                         height=excluded.height, sha256=excluded.sha256,
                         thumb_path=excluded.thumb_path,
                         original_path=excluded.original_path""",
                    (gallery_id, int(row["image_id"]), row["file_name"],
                     int(row["width"]), int(row["height"]), row["sha256"],
                     str(manifest_path.parent / "thumbs" /
                         (row["file_name"].rsplit(".", 1)[0] + ".jpg")),
                     str(manifest_path.parent / "images" / row["file_name"]),
                     now()))


def log_event(action, user=None, detail="", ip="", conn=None):
    row = (now(), user["id"] if user else None,
           user["username"] if user else None, action, detail, ip)
    if conn is not None:
        for attempt in range(5):
            try:
                conn.execute(
                    "INSERT INTO events (ts, user_id, username, action, detail, ip) "
                    "VALUES (?,?,?,?,?,?)", row)
                return
            except sqlite3.OperationalError as error:
                if "locked" not in str(error).lower() or attempt == 4:
                    raise
                time.sleep(0.8 * (attempt + 1))
        return
    for attempt in range(5):
        try:
            with db() as own:
                own.execute(
                    "INSERT INTO events (ts, user_id, username, action, detail, ip) "
                    "VALUES (?,?,?,?,?,?)", row)
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error).lower() or attempt == 4:
                raise
            time.sleep(0.8 * (attempt + 1))
