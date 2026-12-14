"""Configuration for 图溯无人机航拍影像检索与区域定位平台 V1.0.

Everything mutable lives under QIYUAN_DATA_ROOT, outside the repository.
No secret is ever logged or returned by the API.
"""

import os
import secrets
from pathlib import Path

APP_NAME = "图溯无人机航拍影像检索与区域定位平台"
APP_VERSION = "1.0"
APP_SHORT = "图溯"

BASE_DIR = Path(__file__).resolve().parents[1]      # platform/
REPO_ROOT = BASE_DIR.parent                          # qiyuan-uav/

DATA_ROOT = Path(os.environ.get(
    "QIYUAN_DATA_ROOT", r"D:\AI_Management\data\qiyuan-uav")).resolve()

CONFIG_DIR = DATA_ROOT / "config"
DB_DIR = DATA_ROOT / "db"
DB_PATH = Path(os.environ.get("QIYUAN_DB", str(DB_DIR / "qiyuan.db")))
GALLERY_DIR = DATA_ROOT / "gallery"
QUERY_DIR = DATA_ROOT / "queries"
UPLOAD_DIR = QUERY_DIR / "uploads"
JOB_DIR = DATA_ROOT / "jobs"
REPORT_DIR = DATA_ROOT / "reports"
LOG_DIR = DATA_ROOT / "logs"

HOST = os.environ.get("QIYUAN_HOST", "127.0.0.1")
PORT = int(os.environ.get("QIYUAN_PORT", "8200"))

COOKIE_NAME = "qy_session"
CSRF_COOKIE = "qy_csrf"
COOKIE_SECURE = os.environ.get("QIYUAN_COOKIE_SECURE", "0") == "1"
SESSION_HOURS = int(os.environ.get("QIYUAN_SESSION_HOURS", "12"))

MAX_UPLOAD_MB = int(os.environ.get("QIYUAN_MAX_UPLOAD_MB", "8"))
MAX_BATCH_ZIP_MB = int(os.environ.get("QIYUAN_MAX_BATCH_ZIP_MB", "512"))
MAX_BATCH_ITEMS = int(os.environ.get("QIYUAN_MAX_BATCH_ITEMS", "200"))
MAX_IMAGE_PIXELS = int(os.environ.get("QIYUAN_MAX_IMAGE_PIXELS", str(80_000_000)))
MAX_GALLERY_ZIP_MB = int(os.environ.get("QIYUAN_MAX_GALLERY_ZIP_MB", "1024"))
MAX_GALLERY_IMAGES = int(os.environ.get("QIYUAN_MAX_GALLERY_IMAGES", "500"))
MAX_GALLERY_IMAGE_MB = int(os.environ.get("QIYUAN_MAX_GALLERY_IMAGE_MB", "20"))

# Fixed engine invocation parameters. The web layer can never override these,
# and the worker passes exactly this dict to run.py.
ENGINE_PARAMS = {
    "shortlist": 12,
    "anchor_max_count": 64,
    "miss_shortlist": 8,
    "full_match_fallback": 0,
    "fast_top5": 1,
    "wide_search": 1,
    "budget_seconds": 3300,
}
ENGINE_TIMEOUT_SECONDS = int(os.environ.get("QIYUAN_ENGINE_TIMEOUT", "3600"))
ENGINE_RUN_PY = Path(os.environ.get(
    "QIYUAN_ENGINE_RUN_PY", str(REPO_ROOT / "run.py"))).resolve()
# A gallery version is only usable when its manifest says ready.
DEFAULT_GALLERY_ID = os.environ.get("QIYUAN_GALLERY", "gv-001")
PUBLIC_MODE = os.environ.get("QIYUAN_PUBLIC_MODE", "0") == "1"
ALLOW_REGISTRATION = os.environ.get("QIYUAN_ALLOW_REGISTRATION", "1") == "1"


def ensure_dirs():
    for path in (CONFIG_DIR, DB_DIR, GALLERY_DIR, QUERY_DIR, UPLOAD_DIR,
                 JOB_DIR, REPORT_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def jwt_secret():
    """Load or create the per-installation signing key (never logged)."""
    ensure_dirs()
    path = CONFIG_DIR / "jwt_secret.key"
    if path.is_file():
        data = path.read_text(encoding="ascii").strip()
        if len(data) >= 32:
            return data
    data = secrets.token_urlsafe(48)
    path.write_text(data + "\n", encoding="ascii")
    return data
