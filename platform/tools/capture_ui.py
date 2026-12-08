"""Real UI screenshots via Edge headless + Chrome DevTools Protocol.

Logs in through the real API (cookies set by the browser), performs a real
single-image search through the UI, and captures the actual pages.

Usage:
    python platform/tools/capture_ui.py --data-root <dir> [--port 8200]
"""

import argparse
import base64
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import requests
import websocket

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


class CDP:
    def __init__(self, ws_url, timeout=40):
        self.ws = websocket.create_connection(ws_url, timeout=timeout,
                                              max_size=40 * 1024 * 1024)
        self.next_id = 0
        self.events = []

    def send(self, method, params=None, timeout=40):
        self.next_id += 1
        message_id = self.next_id
        self.ws.send(json.dumps({"id": message_id, "method": method,
                                 "params": params or {}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.ws.settimeout(max(0.2, deadline - time.time()))
            raw = self.ws.recv()
            data = json.loads(raw)
            if data.get("id") == message_id:
                if "error" in data:
                    raise RuntimeError(f"{method}: {data['error']}")
                return data.get("result", {})
            self.events.append(data)
        raise TimeoutError(f"CDP timeout: {method}")

    def evaluate(self, expression, await_promise=False):
        result = self.send("Runtime.evaluate", {
            "expression": expression, "awaitPromise": await_promise,
            "returnByValue": True, "userGesture": True})
        if result.get("exceptionDetails"):
            raise RuntimeError(result["exceptionDetails"].get("text", "JS error"))
        return result.get("result", {}).get("value")

    def wait_for(self, expression, timeout=30, interval=0.25):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.evaluate(expression):
                return True
            time.sleep(interval)
        return False


def wait_http(url, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            time.sleep(0.3)
    raise TimeoutError(url)


def screenshot(cdp, path, full_page=False):
    params = {"format": "png", "captureBeyondViewport": full_page}
    data = cdp.send("Page.captureScreenshot", params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(data["data"]))
    print(f"screenshot: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--base", default=None)
    parser.add_argument("--gallery", default="gv-001")
    parser.add_argument("--patch", default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--debug-port", type=int, default=9223)
    args = parser.parse_args()
    data = args.data_root
    out_dir = data / "reports" / "screenshots" / (
        (args.tag + "-" if args.tag else "") + time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = data / "tmp" / f"edge-profile-{int(time.time())}"
    profile.mkdir(parents=True, exist_ok=True)

    text = (data / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)
    base = args.base or f"http://127.0.0.1:{args.port}"

    edge = subprocess.Popen([
        EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--no-first-run", "--no-default-browser-check",
        f"--remote-debugging-port={args.debug_port}",
        f"--user-data-dir={profile}", "--window-size=1440,900",
        "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        version = wait_http(f"http://127.0.0.1:{args.debug_port}/json/version")
        targets = wait_http(f"http://127.0.0.1:{args.debug_port}/json/list")
        target = next(item for item in targets if item["type"] == "page")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 1440, "height": 900, "deviceScaleFactor": 1,
            "mobile": False})

        def goto(url, wait_expr="document.readyState==='complete'", settle=0.8):
            cdp.send("Page.navigate", {"url": url})
            cdp.wait_for(wait_expr, timeout=20)
            time.sleep(settle)

        goto(base + "/", settle=1.4)
        screenshot(cdp, out_dir / "01_portal.png")

        goto(base + "/app", "document.readyState==='complete'", 1.0)
        cdp.wait_for("!!document.querySelector('#login-screen') && !document.querySelector('#login-screen').hidden", 10)
        screenshot(cdp, out_dir / "02_login.png")

        status = cdp.evaluate(
            "fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},"
            f"body:JSON.stringify({{username:{json.dumps(username)},password:{json.dumps(password)}}}),"
            "credentials:'same-origin'}).then(r=>r.status)", await_promise=True)
        print("browser login status:", status)

        cdp.send("Page.reload", {"ignoreCache": True})
        cdp.wait_for("!!document.querySelector('#app-shell') && "
                     "!document.querySelector('#app-shell').hidden", 20)
        cdp.wait_for("!!document.querySelector('.stat-card')", 20)
        time.sleep(1.2)
        screenshot(cdp, out_dir / "03_dashboard.png")

        goto(base + "/app#/gallery",
             "!!document.querySelector('.gallery-grid') || !!document.querySelector('.empty')", 1.6)
        screenshot(cdp, out_dir / "04_gallery.png")

        goto(base + "/app#/batch", "!!document.querySelector('#batch-list')", 1.2)
        screenshot(cdp, out_dir / "05_batch.png")
        if cdp.evaluate("!!document.querySelector('[data-action=\"open-job\"]')"):
            cdp.evaluate("document.querySelector('[data-action=\"open-job\"]').click()")
            cdp.wait_for("!document.querySelector('#modal').hidden", 10)
            time.sleep(0.8)
            screenshot(cdp, out_dir / "05b_batch_detail.png")
            cdp.evaluate("document.querySelector('#modal [data-action=\"modal-close\"]').click()")

        if not args.public:
            goto(base + "/app#/lab", "!!document.querySelector('.metric-grid') || !!document.querySelector('.empty')", 1.2)
            screenshot(cdp, out_dir / "06_lab.png")

            goto(base + "/app#/deliverables", "!!document.querySelector('.export-grid')", 1.2)
            screenshot(cdp, out_dir / "07_deliverables.png")

            goto(base + "/app#/console", "!!document.querySelector('.log-list')", 1.2)
            screenshot(cdp, out_dir / "08_console.png")

        # Real single-image search through the workstation UI.
        goto(base + "/app#/workstation", "!!document.querySelector('#query-file')", 1.0)
        patch = str(Path(args.patch) if args.patch else
                    data / "queries" / "qs-val77" / "patches" /
                    "20260115145214_VIS_0.png")
        document = cdp.send("DOM.getDocument", {"depth": -1})
        node = cdp.send("DOM.querySelector", {
            "nodeId": document["root"]["nodeId"], "selector": "#query-file"})
        cdp.send("DOM.setFileInputFiles", {"nodeId": node["nodeId"],
                                           "files": [patch]})
        cdp.evaluate("document.querySelector('#query-file')"
                     ".dispatchEvent(new Event('change',{bubbles:true}))")
        cdp.wait_for("!!document.querySelector('.query-preview img')", 10)
        cdp.evaluate(f"document.querySelector('#gallery-select').value={json.dumps(args.gallery)}")
        cdp.evaluate("document.querySelector('#gallery-select')"
                     ".dispatchEvent(new Event('change',{bubbles:true}))")
        time.sleep(0.3)
        cdp.evaluate("document.querySelector('#run-search').click()")
        if not cdp.wait_for("document.querySelector('#rb-image').textContent.trim()!=='—'",
                            timeout=180, interval=0.5):
            print("search did not finish; current status:",
                  cdp.evaluate("document.querySelector('#ws-status').innerText"))
        else:
            time.sleep(1.8)
            cdp.wait_for("(()=>{const i=document.querySelector('#stage-img');"
                         "return !!(i&&i.complete&&i.naturalWidth>0)})()", 10)
            time.sleep(0.6)
            print("result:", cdp.evaluate("document.querySelector('#rb-image').textContent"),
                  cdp.evaluate("document.querySelector('#rb-bbox').textContent"),
                  cdp.evaluate("document.querySelector('#rb-score').textContent"))
            screenshot(cdp, out_dir / "09_workstation_result.png")

        goto(base + "/app#/records",
             "!!document.querySelector('.data tbody tr')", 1.3)
        screenshot(cdp, out_dir / "10_records.png")

        print("out_dir:", out_dir)
    finally:
        edge.terminate()
        try:
            edge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            edge.kill()


if __name__ == "__main__":
    main()
