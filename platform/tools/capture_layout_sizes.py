"""Capture layout at 1920, 1200 and 1024 without running a search."""

import json
import re
import subprocess
import time
from pathlib import Path

from capture_ui import CDP, screenshot, wait_http

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
OUT = DATA / "reports" / "screenshots" / time.strftime("sizes-%Y%m%d-%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    profile = DATA / "tmp" / f"edge-sizes-{int(time.time())}"
    profile.mkdir(parents=True, exist_ok=True)
    edge = subprocess.Popen([
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
        "--no-default-browser-check", "--remote-debugging-port=9228",
        f"--user-data-dir={profile}", "--window-size=1920,1080", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http("http://127.0.0.1:9228/json/version")
        targets = wait_http("http://127.0.0.1:9228/json/list")
        target = next(item for item in targets if item["type"] == "page")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")

        def set_size(width, height):
            cdp.send("Emulation.setDeviceMetricsOverride", {
                "width": width, "height": height, "deviceScaleFactor": 1,
                "mobile": False})

        def goto(url, expression, settle=1.0):
            cdp.send("Page.navigate", {"url": url})
            cdp.wait_for(expression, timeout=25)
            time.sleep(settle)

        set_size(1440, 900)
        goto(BASE + "/app", "document.readyState==='complete'", 0.6)
        cdp.evaluate(
            "fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},"
            f"body:JSON.stringify({{username:{json.dumps(username)},password:{json.dumps(password)}}}),"
            "credentials:'same-origin'}).then(r=>r.status)", await_promise=True)
        cdp.send("Page.reload", {"ignoreCache": True})
        cdp.wait_for("!!document.querySelector('#app-shell') && !document.querySelector('#app-shell').hidden", 20)

        for width, height in ((1920, 1080), (1200, 800), (1024, 768)):
            set_size(width, height)
            goto(BASE + "/app#/dashboard", "!!document.querySelector('.stat-card')", 0.8)
            screenshot(cdp, OUT / f"dashboard_{width}.png")
            goto(BASE + "/app#/gallery", "!!document.querySelector('.gallery-grid')", 0.8)
            screenshot(cdp, OUT / f"gallery_{width}.png")
            goto(BASE + "/app#/workstation", "!!document.querySelector('#query-file')", 0.8)
            screenshot(cdp, OUT / f"workstation_{width}.png")
        print("out:", OUT)
    finally:
        edge.terminate()
        try:
            edge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            edge.kill()


if __name__ == "__main__":
    main()
