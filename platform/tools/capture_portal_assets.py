"""Capture portal hero, full page, scenes and login with the new assets."""

import subprocess
import time
from pathlib import Path

from capture_ui import CDP, screenshot, wait_http

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
OUT = DATA / "reports" / "screenshots" / time.strftime("assets-portal-%Y%m%d-%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    profile = DATA / "tmp" / f"edge-portal-{int(time.time())}"
    profile.mkdir(parents=True, exist_ok=True)
    edge = subprocess.Popen([
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
        "--no-default-browser-check", "--remote-debugging-port=9231",
        f"--user-data-dir={profile}", "--window-size=1440,900", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http("http://127.0.0.1:9231/json/version")
        targets = wait_http("http://127.0.0.1:9231/json/list")
        target = next(item for item in targets if item["type"] == "page")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Page.navigate", {"url": BASE + "/"})
        cdp.wait_for("document.readyState==='complete'", timeout=20)
        time.sleep(1.5)
        screenshot(cdp, OUT / "portal_hero.png")

        metrics = cdp.send("Page.getLayoutMetrics")
        size = metrics["cssContentSize"]
        data = cdp.send("Page.captureScreenshot", {
            "format": "png", "captureBeyondViewport": True,
            "clip": {"x": 0, "y": 0, "width": size["width"],
                     "height": min(size["height"], 5200), "scale": 1}})
        import base64
        (OUT / "portal_full.png").write_bytes(base64.b64decode(data["data"]))
        print("full page:", OUT / "portal_full.png", size)

        cdp.evaluate("document.querySelector('#scenes').scrollIntoView()")
        time.sleep(0.6)
        screenshot(cdp, OUT / "portal_scenes.png")
        cdp.evaluate("document.querySelector('#workflow').scrollIntoView()")
        time.sleep(0.6)
        screenshot(cdp, OUT / "portal_workflow.png")

        cdp.send("Page.navigate", {"url": BASE + "/app"})
        cdp.wait_for("!!document.querySelector('#login-screen') && !document.querySelector('#login-screen').hidden && document.readyState==='complete'", timeout=20)
        time.sleep(1.0)
        screenshot(cdp, OUT / "login.png")
        print("out:", OUT)
    finally:
        edge.terminate()
        try:
            edge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            edge.kill()


if __name__ == "__main__":
    main()

