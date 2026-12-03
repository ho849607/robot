"""실제 Google Chrome 브라우저(CDP) 기반 ParcelVision V3 웹 대시보드 & 141장 라벨 검토 UI E2E 검증기."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

V3_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = V3_DIR / "runs" / "browser_e2e"
VERIFY_JSON = V3_DIR / "reports" / "verification_v3.json"


def find_chromium_binary() -> str:
    """macOS / Windows(Chrome·Edge) / Linux 크로스플랫폼 브라우저 실행 파일 탐색."""
    candidates = [
        os.environ.get("CHROME_BIN", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome") or "",
        shutil.which("chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("msedge") or "",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    raise FileNotFoundError("Chrome 또는 Edge 브라우저를 찾을 수 없습니다. CHROME_BIN 환경변수를 지정하세요.")


class SimpleCDPClient:
    """표준 라이브러리만 사용하는 경량 RFC-6455 WebSocket Chrome DevTools 클라이언트."""

    def __init__(self, ws_url: str):
        u = urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=15.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {u.path} HTTP/1.1\r\n"
            f"Host: {u.hostname}:{u.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        assert b" 101 " in buf, f"Handshake failed: {buf[:200]}"
        self._id = 0
        self.js_errors: list[str] = []

    def _send_ws(self, payload: bytes) -> None:
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x81])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise EOFError("WebSocket closed")
            out.extend(chunk)
        return bytes(out)

    def _recv_ws(self) -> str:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise EOFError("WebSocket close frame")
            if opcode == 0x9:  # ping -> pong
                self.sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
                continue
            if opcode == 0x1:
                return data.decode("utf-8")

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        cid = self._id
        self._send_ws(json.dumps({"id": cid, "method": method, "params": params or {}}).encode("utf-8"))
        while True:
            msg = json.loads(self._recv_ws())
            if msg.get("method") == "Runtime.exceptionThrown":
                self.js_errors.append(json.dumps(msg.get("params", {})))
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error in {method}: {msg['error']}")
                return msg.get("result", {})

    def eval_js(self, expr: str):
        res = self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def screenshot(self, path: Path) -> None:
        res = self.call("Page.captureScreenshot", {"format": "png"})
        path.write_bytes(base64.b64decode(res["data"]))

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(tempfile.mkdtemp(prefix="pv_v3_chrome_"))

    debug_port = 9239
    target_url = "http://127.0.0.1:8790/"
    proc = subprocess.Popen(
        [
            find_chromium_binary(),
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1480,980",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={profile_dir}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    cdp = None
    try:
        ver_info = None
        for _ in range(40):
            try:
                ver_info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/version", timeout=1).read())
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list", timeout=1).read())
                page_targets = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if page_targets:
                    ws_url = page_targets[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError("Failed to connect to headless Google Chrome target")

        cdp = SimpleCDPClient(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Page.navigate", {"url": target_url})
        time.sleep(1.2)
        # 이전에 일시정지 상태였더라도 camera:0 실시간 스트림이 RUNNING 상태인지 보장
        cdp.eval_js("""(() => {
            const sel = document.getElementById('selSource');
            if(sel) sel.value = 'camera:0';
            return sendCtrl('start');
        })()""")
        time.sleep(1.8)

        # 1) 초기 실시간 카메라 대시보드 확인
        step1 = cdp.eval_js("""(() => ({
            title: document.title,
            hdrModel: document.getElementById('hdrModel').textContent,
            hdrCam: document.getElementById('hdrCam').textContent,
            lblState: document.getElementById('lblState').textContent,
            fps: parseFloat(document.getElementById('kpiFps').textContent),
            inferMs: parseFloat(document.getElementById('kpiMs').textContent),
            imgW: document.getElementById('liveImg').naturalWidth,
            imgH: document.getElementById('liveImg').naturalHeight,
            jsonParsed: JSON.parse(document.getElementById('jsonOut').textContent)
        }))()""")
        cdp.screenshot(OUT_DIR / "01_dashboard_camera_live.png")

        # 2) 일시정지(Pause) 및 종료(Stop) 버튼 클릭 검증
        cdp.eval_js("sendCtrl('pause')")
        time.sleep(0.3)
        paused_state = cdp.eval_js("document.getElementById('lblState').textContent")

        cdp.eval_js("sendCtrl('stop')")
        time.sleep(0.4)
        stopped_state = cdp.eval_js("document.getElementById('lblState').textContent")

        # 3) 다중 택배 검증 스트림 선택 후 시작(Start) 클릭 검증
        cdp.eval_js("""(() => {
            const sel = document.getElementById('selSource');
            const opt = [...sel.options].find(o => o.value.includes('multiparcel_stream.mp4'));
            if(opt) sel.value = opt.value;
            return sendCtrl('start');
        })()""")
        time.sleep(2.0)
        step_multi = cdp.eval_js("""(() => ({
            lblState: document.getElementById('lblState').textContent,
            kpiCount: parseInt(document.getElementById('kpiCount').textContent, 10),
            fps: parseFloat(document.getElementById('kpiFps').textContent),
            rows: document.querySelectorAll('#detTbody tr').length,
            jsonParsed: JSON.parse(document.getElementById('jsonOut').textContent)
        }))()""")
        cdp.screenshot(OUT_DIR / "02_dashboard_multiparcel_stream.png")

        # 4) 카메라 연결 실패(camera:99) 시뮬레이션 및 UI 오류 배너 검증
        cdp.eval_js("""(() => {
            const sel = document.getElementById('selSource');
            sel.value = 'camera:99';
            return sendCtrl('start');
        })()""")
        time.sleep(0.5)
        step_err = cdp.eval_js("""(() => ({
            lblState: document.getElementById('lblState').textContent,
            hdrCam: document.getElementById('hdrCam').textContent,
            errHidden: document.getElementById('camErrBox').classList.contains('hidden'),
            errText: document.getElementById('camErrBox').innerText
        }))()""")
        cdp.screenshot(OUT_DIR / "03_dashboard_camera_error.png")

        # 실시간 카메라(camera:0)로 복귀
        cdp.eval_js("""(() => {
            const sel = document.getElementById('selSource');
            sel.value = 'camera:0';
            return sendCtrl('start');
        })()""")

        # 5) 탭 2: 신규 골판지 상자 141장 라벨 검토 UI 검증
        cdp.eval_js("switchTab('rev')")
        time.sleep(1.2)
        rev_initial = cdp.eval_js("""(() => ({
            totalCount: allRevItems.length,
            summaryPills: document.getElementById('revSummaryPills').innerText,
            candBanner: document.getElementById('candBanner').innerText,
            buttonsExist: ['box_normal','box_dent','box_tear','bag_normal','bag_tear','REVIEW'].every(k => !!document.getElementById('cbtn_'+k))
        }))()""")

        # 노출 80% 이상 정상 후보 필터 선택 -> 첫 이미지 로드 대기 -> box_normal 확정 클릭 -> 스크린샷 -> REVIEW 복원
        cdp.eval_js("""(() => {
            document.getElementById('selRevFilter').value = 'cand_high';
            applyRevFilter();
        })()""")
        time.sleep(0.8)
        cdp.eval_js("saveDecision('box_normal')")
        time.sleep(0.5)
        rev_after_confirm = cdp.eval_js("""(() => ({
            fltCount: parseInt(document.getElementById('fltCount').textContent, 10),
            revImgW: document.getElementById('revImg').naturalWidth,
            confirmedCount: revSummary.human_confirmed_count,
            currentConfirmedClass: filteredRev[revIdx].confirmed_class
        }))()""")
        cdp.screenshot(OUT_DIR / "04_review_ui_141_boxes.png")

        # 임의 라벨이 남지 않도록 즉시 REVIEW 상태로 복원
        cdp.eval_js("saveDecision('REVIEW')")
        time.sleep(0.4)
        rev_restored_count = cdp.eval_js("revSummary.human_confirmed_count")
        cdp.eval_js("switchTab('dash')")

        all_ok = (
            step1["lblState"] == "RUNNING"
            and "LOADED" in step1["hdrModel"]
            and "CONNECTED" in step1["hdrCam"]
            and step1["imgW"] > 0
            and step1["jsonParsed"]["robot_ready"] is False
            and paused_state == "PAUSED"
            and stopped_state == "STOPPED"
            and step_multi["lblState"] == "RUNNING"
            and step_multi["kpiCount"] >= 2
            and step_err["lblState"] == "ERROR"
            and not step_err["errHidden"]
            and rev_initial["totalCount"] == 141
            and rev_initial["buttonsExist"] is True
            and rev_after_confirm["revImgW"] > 0
            and rev_after_confirm["confirmedCount"] == 1
            and rev_after_confirm["currentConfirmedClass"] == "box_normal"
            and rev_restored_count == 0
            and len(cdp.js_errors) == 0
        )

        browser_result = {
            "status": "PASS" if all_ok else "FAIL",
            "verified_at": datetime.now().isoformat(timespec="seconds"),
            "browser": ver_info.get("Browser") if ver_info else "Google Chrome",
            "js_exceptions": cdp.js_errors,
            "dashboard_initial_camera": {
                "hdrModel": step1["hdrModel"],
                "hdrCam": step1["hdrCam"],
                "lblState": step1["lblState"],
                "fps": step1["fps"],
                "inferMs": step1["inferMs"],
                "liveImgSize": [step1["imgW"], step1["imgH"]],
                "robot_ready": step1["jsonParsed"]["robot_ready"],
            },
            "button_transitions": {
                "pause_button_state": paused_state,
                "stop_button_state": stopped_state,
                "start_multiparcel_state": step_multi["lblState"],
            },
            "multiparcel_stream_in_browser": {
                "kpiCount": step_multi["kpiCount"],
                "fps": step_multi["fps"],
                "table_rows": step_multi["rows"],
                "objects_in_json": len(step_multi["jsonParsed"].get("objects", [])),
            },
            "camera_error_banner_in_browser": step_err,
            "review_141_ui_in_browser": {
                "total_items": rev_initial["totalCount"],
                "all_5_class_buttons_present": rev_initial["buttonsExist"],
                "high_visibility_candidates": rev_after_confirm["fltCount"],
                "review_image_natural_width": rev_after_confirm["revImgW"],
                "confirm_roundtrip_confirmed_count": rev_after_confirm["confirmedCount"],
                "restored_confirmed_count": rev_restored_count,
            },
            "screenshots": [
                str(OUT_DIR / "01_dashboard_camera_live.png"),
                str(OUT_DIR / "02_dashboard_multiparcel_stream.png"),
                str(OUT_DIR / "03_dashboard_camera_error.png"),
                str(OUT_DIR / "04_review_ui_141_boxes.png"),
            ],
        }

        if VERIFY_JSON.is_file():
            full_v3 = json.loads(VERIFY_JSON.read_text(encoding="utf-8"))
            full_v3["checks"]["real_browser_ui"] = browser_result
            full_v3["overall_status"] = (
                "ALL_PASS"
                if all(v.get("status") == "PASS" for v in full_v3["checks"].values())
                else "PARTIAL"
            )
            VERIFY_JSON.write_text(json.dumps(full_v3, ensure_ascii=False, indent=2), encoding="utf-8")

        print(json.dumps(browser_result, ensure_ascii=False, indent=2))
    finally:
        if cdp:
            cdp.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
