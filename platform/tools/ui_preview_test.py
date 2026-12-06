"""UI-level checks for gallery import, accounts, and responsive preview layout."""

import json
import re
import subprocess
import time
import zipfile
from pathlib import Path

from capture_ui import CDP, screenshot, wait_http

BASE = "http://127.0.0.1:8201"
DATA = Path(r"D:\AI_Management\data\qiyuan-uav-preview")
OUT = DATA / "reports" / "screenshots" / time.strftime("ui-%Y%m%d-%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    text = (DATA / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")
    username = re.search(r"用户名:\s*(\S+)", text).group(1)
    password = re.search(r"口令:\s*(\S+)", text).group(1)

    zip_path = DATA / "tmp" / "ui-import.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    source = DATA / "gallery" / "gv-syn-001" / "images"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.iterdir())[10:16]:
            archive.write(path, arcname=path.name)

    profile = DATA / "tmp" / f"edge-ui-{int(time.time())}"
    profile.mkdir(parents=True, exist_ok=True)
    edge = subprocess.Popen([
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
        "--no-default-browser-check", "--remote-debugging-port=9226",
        f"--user-data-dir={profile}", "--window-size=1440,900", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http("http://127.0.0.1:9226/json/version")
        targets = wait_http("http://127.0.0.1:9226/json/list")
        target = next(item for item in targets if item["type"] == "page")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})

        def goto(url, expression="document.readyState==='complete'", settle=0.8):
            cdp.send("Page.navigate", {"url": url})
            cdp.wait_for(expression, timeout=25)
            time.sleep(settle)

        goto(BASE + "/app", "document.readyState==='complete'", 0.8)
        status = cdp.evaluate(
            "fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},"
            f"body:JSON.stringify({{username:{json.dumps(username)},password:{json.dumps(password)}}}),"
            "credentials:'same-origin'}).then(r=>r.status)", await_promise=True)
        print("login:", status)
        cdp.send("Page.reload", {"ignoreCache": True})
        cdp.wait_for("!!document.querySelector('#app-shell') && !document.querySelector('#app-shell').hidden", 20)
        cdp.wait_for("!!document.querySelector('.stat-card')", 20)

        goto(BASE + "/app#/gallery",
             "!!document.querySelector('#gallery-import')", 1.0)
        screenshot(cdp, OUT / "gallery_import_entry.png")
        cdp.evaluate("document.querySelector('#gallery-import').click()")
        cdp.wait_for("!document.querySelector('#modal').hidden", 10)
        time.sleep(0.6)
        screenshot(cdp, OUT / "gallery_import_modal.png")
        document = cdp.send("DOM.getDocument", {"depth": -1})
        node = cdp.send("DOM.querySelector", {
            "nodeId": document["root"]["nodeId"], "selector": "#import-zip"})
        cdp.send("DOM.setFileInputFiles", {"nodeId": node["nodeId"],
                                           "files": [str(zip_path)]})
        cdp.evaluate("document.querySelector('#import-gallery-id').value='gv-ui-02'")
        cdp.evaluate("document.querySelector('#import-note').value='UI 导入验收'")
        cdp.evaluate("document.querySelector('#gallery-import-form').requestSubmit()")
        finished = cdp.wait_for("document.querySelector('#modal').hidden", 90, 0.5)
        print("gallery import modal closed:", finished)
        time.sleep(1.0)
        screenshot(cdp, OUT / "gallery_after_import.png")
        versions = cdp.evaluate(
            "fetch('/api/gallery/versions').then(r=>r.json()).then(d=>d.versions.map(v=>v.gallery_id))",
            await_promise=True)
        print("versions:", versions)

        goto(BASE + "/app#/console",
             "!!document.querySelector('.account-table tbody tr')", 1.0)
        time.sleep(4.5)
        screenshot(cdp, OUT / "console_accounts.png")
        account_text = cdp.evaluate("document.querySelector('.account-table').innerText")
        print("accounts:", account_text.replace("\n", " | ")[:300])

        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 1920, "height": 1080, "deviceScaleFactor": 1, "mobile": False})
        goto(BASE + "/app#/dashboard", "!!document.querySelector('.stat-card')", 1.0)
        screenshot(cdp, OUT / "dashboard_1920.png")
        goto(BASE + "/app#/workstation",
             "!!document.querySelector('#query-file')", 1.0)
        screenshot(cdp, OUT / "workstation_1920.png")

        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 1200, "height": 800, "deviceScaleFactor": 1, "mobile": False})
        goto(BASE + "/app#/workstation",
             "!!document.querySelector('#query-file')", 1.0)
        screenshot(cdp, OUT / "workstation_1200.png")
        goto(BASE + "/app#/gallery", "!!document.querySelector('.gallery-grid')", 1.0)
        screenshot(cdp, OUT / "gallery_1200.png")
        print("out:", OUT)
    finally:
        edge.terminate()
        try:
            edge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            edge.kill()


if __name__ == "__main__":
    main()
