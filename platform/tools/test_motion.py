"""Verify motion hooks and reduced-motion fallback in the preview UI."""

import json
import re
import subprocess
import time
from pathlib import Path

from capture_ui import CDP, EDGE, wait_http

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
PORT = 9238


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    profile = DATA / "tmp" / f"edge-motion-{int(time.time())}"
    profile.mkdir(parents=True, exist_ok=True)
    edge = subprocess.Popen([
        EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--no-first-run", "--no-default-browser-check",
        f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
        "--window-size=1440,900", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{PORT}/json/version")
        targets = wait_http(f"http://127.0.0.1:{PORT}/json/list")
        target = next(item for item in targets if item["type"] == "page")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Emulation.setDeviceMetricsOverride",
                 {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
        cdp.send("Page.navigate", {"url": BASE + "/app"})
        cdp.wait_for("document.readyState==='complete'")
        status = cdp.evaluate(
            "fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},"
            f"body:JSON.stringify({{username:{json.dumps(username)},password:{json.dumps(password)}}}),"
            "credentials:'same-origin'}).then(r=>r.status)", await_promise=True)
        print("login:", status)
        cdp.send("Page.reload", {"ignoreCache": True})
        cdp.wait_for("!!document.querySelector('.stat-card')", 20)
        time.sleep(1.4)
        dashboard = cdp.evaluate("""({
          route: document.body.dataset.route,
          animClass: document.querySelector('#view').classList.contains('anim-enter'),
          titleAnim: getComputedStyle(document.querySelector('.section-title')).animationName,
          ambientAnim: getComputedStyle(document.body, '::before').animationName,
          counter: document.querySelector('.stat-value .countup').textContent,
          progress: !!document.querySelector('#route-progress'),
          overflow: document.documentElement.scrollWidth > window.innerWidth
        })""")
        print("dashboard:", dashboard)

        cdp.send("Page.navigate", {"url": BASE + "/app#/gallery"})
        cdp.wait_for("!!document.querySelector('.image-card')", 20)
        time.sleep(0.5)
        gallery = cdp.evaluate("""({
          cards: document.querySelectorAll('.image-card').length,
          cardAnim: getComputedStyle(document.querySelector('.image-card')).animationName,
          titleBg: getComputedStyle(document.querySelector('.section-title')).backgroundImage.includes('scene-farmland'),
          overflow: document.documentElement.scrollWidth > window.innerWidth
        })""")
        print("gallery:", gallery)

        cdp.send("Emulation.setEmulatedMedia", {
            "features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
        cdp.send("Page.navigate", {"url": BASE + "/app#/dashboard"})
        cdp.wait_for("!!document.querySelector('.stat-card')", 20)
        time.sleep(0.5)
        reduced = cdp.evaluate("""({
          reduced: window.matchMedia('(prefers-reduced-motion: reduce)').matches,
          titleAnim: getComputedStyle(document.querySelector('.section-title')).animationName,
          ambientAnim: getComputedStyle(document.body, '::before').animationName,
          counter: document.querySelector('.stat-value .countup').textContent
        })""")
        print("reduced:", reduced)
    finally:
        edge.terminate()
        try:
            edge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            edge.kill()


if __name__ == "__main__":
    main()
