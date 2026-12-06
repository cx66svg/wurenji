"""Preview-only worker launcher: forces the isolated preview data root."""

import os
import runpy

os.environ["QIYUAN_DATA_ROOT"] = r"D:\AI_Management\data\qiyuan-uav-preview"
os.environ["QIYUAN_HOST"] = "127.0.0.1"
os.environ["QIYUAN_PORT"] = "8201"

runpy.run_path("worker.py", run_name="__main__")
