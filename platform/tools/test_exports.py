"""Verify CSV / JSON / PDF exports are real and parseable."""

import io
import json
import re
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8200"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav")


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    session = requests.Session()
    login = session.post(f"{BASE}/api/auth/login",
                         json={"username": username, "password": password}, timeout=20)
    login.raise_for_status()
    out = DATA / "reports"
    out.mkdir(parents=True, exist_ok=True)

    pdf = session.get(f"{BASE}/api/reports/searches.pdf", timeout=60)
    print("pdf", pdf.status_code, pdf.headers.get("content-type"), len(pdf.content))
    (out / "export_test.pdf").write_bytes(pdf.content)
    print("pdf magic:", pdf.content[:5])

    csv_response = session.get(f"{BASE}/api/reports/searches.csv", timeout=60)
    print("csv", csv_response.status_code, len(csv_response.content),
          "bom:", csv_response.content[:3] == b"\xef\xbb\xbf")
    (out / "export_test.csv").write_bytes(csv_response.content)

    payload = session.get(f"{BASE}/api/reports/searches.json", timeout=60).json()
    print("json count:", payload["count"])
    (out / "export_test.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
