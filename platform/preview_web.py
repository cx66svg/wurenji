"""Preview-only launcher: forces an isolated data root and port 8201."""

import os

os.environ["QIYUAN_DATA_ROOT"] = r"D:\AI_Management\data\qiyuan-uav-preview"
os.environ["QIYUAN_HOST"] = "127.0.0.1"
os.environ["QIYUAN_PORT"] = "8201"

import uvicorn  # noqa: E402

uvicorn.run("app.main:app", host="127.0.0.1", port=8201)
