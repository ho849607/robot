"""ParcelVision 라벨 검토 및 수정 도구 (Web UI + OpenCV GUI + CLI).

주요 규칙 반영:
  - 5개 클래스: 0:bag_normal, 1:bag_tear, 2:box_normal, 3:box_dent, 4:box_tear
  - 비닐 포장의 자연스러운 주름은 불량(bag_tear)으로 분류하지 않음
  - 골판지 상자에 찌그러짐(box_dent)과 찢어짐(box_tear)이 동시에 있으면
    초기 실험 규칙에 따라 box_tear(4)를 우선 적용하고 composite_damage=1, damage_types="box_dent+box_tear" 기록
  - 파손 여부가 불명확하거나 파손 부위가 화면 밖에 있으면 정상으로 임의 분류하지 않고 label_status="review" 로 표시

사용법:
  python scripts/review_tool.py --summary                 # 현재 라벨/검토 현황 요약 출력
  python scripts/review_tool.py --export-preview          # 바운딩 박스 검토 이미지를 results/label_review/ 에 저장
  python scripts/review_tool.py --web --port 8765         # 브라우저 기반 대화형 라벨 수정/검토 UI 실행
  python scripts/review_tool.py --gui                     # OpenCV 데스크톱 창으로 검토/수정
  python scripts/review_tool.py --set UID --status verified --class bag_normal [--bbox cx,cy,w,h] [--composite] [--reason ...]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from autolabel import ANN_COLS
from common import (ANNOTATIONS_CSV, CLASS_NAMES, CLASS_TO_ID, MANIFEST_CSV, PROC_IMG_DIR,
                    RESULTS_DIR, is_defect, read_csv, write_csv, xyxy_to_yolo, yolo_line_to_xyxy)


def load_annotations() -> list[dict]:
    rows = read_csv(ANNOTATIONS_CSV)
    for r in rows:
        for c in ANN_COLS:
            r.setdefault(c, "")
    return rows


def save_annotations(rows: list[dict]) -> None:
    write_csv(ANNOTATIONS_CSV, rows, ANN_COLS)


def apply_domain_rules(row: dict) -> dict:
    """복합 파손 우선순위 및 불명확 이미지 검토 규칙을 강제 적용."""
    comp = str(row.get("composite_damage", "0")).strip() in ("1", "true", "True", "yes")
    row["composite_damage"] = 1 if comp else 0
    if comp:
        # 찌그러짐 + 찢어짐 동시 존재 시 초기 실험에서는 box_tear(4) 우선 적용
        row["class_name"] = "box_tear"
        row["class_id"] = CLASS_TO_ID["box_tear"]
        if not row.get("damage_types"):
            row["damage_types"] = "box_dent+box_tear"
    elif row.get("class_name") in CLASS_TO_ID:
        row["class_id"] = CLASS_TO_ID[row["class_name"]]
        if not row.get("damage_types"):
            row["damage_types"] = row["class_name"] if is_defect(row["class_name"]) else "none"

    if row.get("label_status") == "review":
        row["class_confirmed"] = 0
        if not row.get("review_reason"):
            row["review_reason"] = "damage_unclear_or_out_of_frame"
    elif row.get("label_status") == "verified":
        row["class_confirmed"] = 1

    # YOLO 문자열의 class_id 동기화
    if row.get("yolo") and row.get("class_id") != "":
        lines = []
        for ln in row["yolo"].split("|"):
            parts = ln.strip().split()
            if len(parts) == 5:
                parts[0] = str(row["class_id"])
                lines.append(" ".join(parts))
        row["yolo"] = "|".join(lines)

    row["updated_at"] = datetime.now().isoformat(timespec="seconds")
    return row


def print_summary() -> None:
    rows = load_annotations()
    if not rows:
        print("annotations.csv 가 비어 있습니다. 먼저 autolabel.py 를 실행하세요.")
        return
    st = Counter(r["label_status"] for r in rows)
    cls = Counter(r["class_name"] or "(unset)" for r in rows)
    comp = sum(1 for r in rows if str(r.get("composite_damage")) == "1")
    print(f"총 라벨 대상 이미지: {len(rows)}장")
    print(f"  상태별 분포   : {dict(st)}")
    print(f"  클래스별 분포 : {dict(cls)}")
    print(f"  복합 파손 기록: {comp}장")
    print("\n상세 목록:")
    for r in rows:
        print(f"  - {r['uid']:36s} | {r['class_name'] or 'N/A':10s} | status={r['label_status']:8s} "
              f"| score={r.get('auto_score',''):5s} | yolo={r.get('yolo','')}")


def export_preview() -> Path:
    rows = load_annotations()
    out_dir = RESULTS_DIR / "label_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        p = PROC_IMG_DIR / f"{r['uid']}.jpg"
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        status = r.get("label_status", "auto")
        color = {"verified": (0, 200, 0), "auto": (0, 180, 255), "review": (0, 0, 255), "rejected": (128, 128, 128)}.get(status, (255, 160, 0))
        if r.get("yolo"):
            for ln in r["yolo"].split("|"):
                cid, (x1, y1, x2, y2) = yolo_line_to_xyxy(ln, w, h)
                cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, max(3, w // 250))
                tag = f"{cname} [{status}]"
                if str(r.get("composite_damage")) == "1":
                    tag += " (COMPOSITE: dent+tear)"
                cv2.putText(img, tag, (max(10, int(x1) + 6), max(36, int(y1) + 36)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if r.get("auto_flags") or r.get("review_reason"):
            info = f"flags={r.get('auto_flags','')} reason={r.get('review_reason','')}".strip()
            cv2.putText(img, info, (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        cv2.imwrite(str(out_dir / f"{r['uid']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"라벨 검토 프리뷰 저장 완료 ({len(rows)}장): {out_dir}")
    return out_dir


def cli_update(args) -> None:
    rows = load_annotations()
    target = args.set
    matched = [r for r in rows if r["uid"] == target or r["file_name"] == target]
    if not matched:
        raise SystemExit(f"대상을 찾을 수 없음: {target}")
    for r in matched:
        if args.cls:
            if args.cls not in CLASS_TO_ID:
                raise SystemExit(f"허용되지 않는 클래스: {args.cls} (허용: {CLASS_NAMES})")
            r["class_name"] = args.cls
            r["class_id"] = CLASS_TO_ID[args.cls]
        if args.status:
            r["label_status"] = args.status
        if args.bbox:
            vals = [float(x) for x in args.bbox.split(",")]
            if len(vals) != 4:
                raise SystemExit("--bbox 는 cx,cy,w,h 정규화 좌표 4개여야 합니다.")
            cid = r.get("class_id") if r.get("class_id") != "" else 0
            r["yolo"] = f"{cid} {vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f} {vals[3]:.6f}"
            r["label_source"] = "manual_cli"
        if args.composite is not None:
            r["composite_damage"] = 1 if args.composite else 0
        if args.reason is not None:
            r["review_reason"] = args.reason
        if args.notes is not None:
            r["notes"] = args.notes
        apply_domain_rules(r)
    save_annotations(rows)
    print(f"업데이트 완료: {[r['uid'] for r in matched]}")


def run_gui() -> None:
    rows = load_annotations()
    if not rows:
        print("검토할 항목이 없습니다.")
        return
    win = "ParcelVision Review [y]verify [0-4]class [c]composite [u]unclear/review [r]redraw [n/p]nav [q]quit"
    idx = 0
    while 0 <= idx < len(rows):
        r = rows[idx]
        p = PROC_IMG_DIR / f"{r['uid']}.jpg"
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        scale = min(1.0, 1100 / max(h, w))
        while True:
            vis = img.copy()
            if r.get("yolo"):
                for ln in r["yolo"].split("|"):
                    _, (x1, y1, x2, y2) = yolo_line_to_xyxy(ln, w, h)
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 3)
            hdr = f"[{idx+1}/{len(rows)}] {r['file_name']} cls={r['class_name']} status={r['label_status']} comp={r['composite_damage']}"
            cv2.putText(vis, hdr, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2)
            cv2.putText(vis, "Rule: Natural bag wrinkles != bag_tear | dent+tear -> [c] box_tear+composite | unclear -> [u] review",
                        (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow(win, cv2.resize(vis, None, fx=scale, fy=scale))
            k = cv2.waitKey(0) & 0xFF
            if ord("0") <= k <= ord("4"):
                cid = k - ord("0")
                r["class_name"] = CLASS_NAMES[cid]
                r["class_id"] = cid
                r["composite_damage"] = 0
                apply_domain_rules(r)
            elif k == ord("c"):
                r["composite_damage"] = 0 if str(r.get("composite_damage")) == "1" else 1
                apply_domain_rules(r)
            elif k == ord("u"):
                r["label_status"] = "review"
                r["review_reason"] = "unclear_or_unseen_damage"
                apply_domain_rules(r)
            elif k == ord("r"):
                roi = cv2.selectROI(win, cv2.resize(img, None, fx=scale, fy=scale), showCrosshair=True)
                if roi[2] > 0 and roi[3] > 0:
                    x1, y1 = roi[0] / scale, roi[1] / scale
                    x2, y2 = (roi[0] + roi[2]) / scale, (roi[1] + roi[3]) / scale
                    cx, cy, bw, bh = xyxy_to_yolo([x1, y1, x2, y2], w, h)
                    cid = r["class_id"] if r["class_id"] != "" else 0
                    r["yolo"] = f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                    r["label_source"] = "manual_gui"
            elif k in (ord("y"), ord("n"), ord("p"), ord("q")):
                if k == ord("y"):
                    r["label_status"] = "verified"
                    apply_domain_rules(r)
                save_annotations(rows)
                if k == ord("q"):
                    cv2.destroyAllWindows()
                    return
                idx += -1 if k == ord("p") else 1
                break
    cv2.destroyAllWindows()


HTML_PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>ParcelVision 라벨 검토 도구</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:0;background:#111827;color:#f3f4f6;display:flex;height:100vh}
#side{width:360px;padding:16px;background:#1f2937;overflow-y:auto;border-right:1px solid #374151}
#main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:12px;overflow:auto}
canvas{max-width:95%;max-height:82vh;border:1px solid #4b5563;cursor:crosshair;background:#000}
button,select,input,textarea{width:100%;margin:4px 0;padding:8px;border-radius:6px;border:1px solid #4b5563;background:#374151;color:#fff;box-sizing:border-box}
button{cursor:pointer;font-weight:600} button.pri{background:#059669;border-color:#059669}
button.warn{background:#d97706;border-color:#d97706}
.rule{font-size:12px;background:#111827;padding:8px;border-radius:6px;color:#9ca3af;margin-bottom:10px;line-height:1.45}
.row{display:flex;gap:6px}
</style></head><body>
<div id="side">
  <h3 style="margin-top:0">ParcelVision 라벨 검토</h3>
  <div class="rule">
    • <b>비닐 자연 주름</b>은 정상(<code>bag_normal</code>)으로 유지<br>
    • <b>상자 찌그러짐+찢어짐 복합 파손</b> 체크 시 초기 실험 규칙에 따라 <code>box_tear</code> 우선 적용 + 메타데이터 기록<br>
    • <b>파손 불명확/미촬영</b> 시 임의 정상 분류 금지 → <code>검토 대상(review)</code> 선택<br>
    • 캔버스에서 마우스 드래그로 Bounding Box 재지정 가능
  </div>
  <div id="pos" style="font-size:13px;margin-bottom:6px"></div>
  <label>클래스</label>
  <select id="cls">
    <option value="bag_normal">0: bag_normal (정상 비닐)</option>
    <option value="bag_tear">1: bag_tear (비닐 찢어짐)</option>
    <option value="box_normal">2: box_normal (정상 상자)</option>
    <option value="box_dent">3: box_dent (상자 찌그러짐)</option>
    <option value="box_tear">4: box_tear (상자 찢어짐)</option>
  </select>
  <label style="display:flex;align-items:center;gap:8px;margin:8px 0">
    <input type="checkbox" id="comp" style="width:auto"> 복합 파손 (box_dent + box_tear → box_tear 우선)
  </label>
  <label>검토 사유 (불명확/제외 시)</label>
  <input id="reason" placeholder="예: 뒷면 미촬영, 파손 여부 불명확">
  <label>메모</label>
  <textarea id="notes" rows="2"></textarea>
  <button class="pri" onclick="save('verified')">✓ 확정 저장 (verified) 후 다음</button>
  <button class="warn" onclick="save('review')">⚠ 검토 보류 (review - 불명확)</button>
  <button onclick="save('rejected')">✕ 제외 (rejected)</button>
  <div class="row">
    <button onclick="go(-1)">◀ 이전</button>
    <button onclick="go(1)">다음 ▶</button>
  </div>
</div>
<div id="main"><canvas id="cv"></canvas><div id="meta" style="margin-top:8px;font-size:13px;color:#d1d5db"></div></div>
<script>
let items=[], idx=0, img=new Image(), box=null, drag=null;
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
async function load(){ items=await (await fetch('/api/items')).json(); show(); }
function parseYolo(y){ if(!y) return null; const p=y.split('|')[0].trim().split(/\\s+/).map(Number); return p.length===5?{cx:p[1],cy:p[2],w:p[3],h:p[4]}:null; }
function show(){
  if(!items.length) return;
  const it=items[idx];
  document.getElementById('pos').textContent=`[${idx+1} / ${items.length}] ${it.file_name} (${it.label_status})`;
  document.getElementById('cls').value=it.class_name||'bag_normal';
  document.getElementById('comp').checked=String(it.composite_damage)==='1';
  document.getElementById('reason').value=it.review_reason||'';
  document.getElementById('notes').value=it.notes||'';
  box=parseYolo(it.yolo);
  img.onload=()=>{ cv.width=img.naturalWidth; cv.height=img.naturalHeight; draw(); };
  img.src='/img/'+encodeURIComponent(it.uid)+'?t='+Date.now();
}
function draw(){
  ctx.drawImage(img,0,0);
  if(box){
    const x=(box.cx-box.w/2)*cv.width, y=(box.cy-box.h/2)*cv.height, w=box.w*cv.width, h=box.h*cv.height;
    ctx.strokeStyle='#10b981'; ctx.lineWidth=Math.max(4, cv.width/250); ctx.strokeRect(x,y,w,h);
    document.getElementById('meta').textContent=`YOLO bbox: ${box.cx.toFixed(4)} ${box.cy.toFixed(4)} ${box.w.toFixed(4)} ${box.h.toFixed(4)}`;
  }
}
function pt(e){ const r=cv.getBoundingClientRect(); return {x:(e.clientX-r.left)*cv.width/r.width, y:(e.clientY-r.top)*cv.height/r.height}; }
cv.onmousedown=e=>{ drag=pt(e); };
cv.onmousemove=e=>{ if(!drag) return; const p=pt(e); box={cx:((drag.x+p.x)/2)/cv.width, cy:((drag.y+p.y)/2)/cv.height, w:Math.abs(p.x-drag.x)/cv.width, h:Math.abs(p.y-drag.y)/cv.height}; draw(); };
cv.onmouseup=()=>{ drag=null; };
document.getElementById('comp').onchange=e=>{ if(e.target.checked) document.getElementById('cls').value='box_tear'; };
async function save(st){
  const it=items[idx];
  const payload={uid:it.uid, class_name:document.getElementById('cls').value, composite_damage:document.getElementById('comp').checked?1:0,
    label_status:st, review_reason:document.getElementById('reason').value, notes:document.getElementById('notes').value, box};
  const updated=await (await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})).json();
  items[idx]=updated; if(idx<items.length-1) idx++; show();
}
function go(d){ idx=Math.max(0,Math.min(items.length-1,idx+d)); show(); }
load();
</script></body></html>
"""


def run_web(port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                b = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b)
            elif u.path == "/api/items":
                b = json.dumps(load_annotations(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(b)
            elif u.path.startswith("/img/"):
                uid = parse_qs(u.query).get("uid", [u.path[5:]])[0]
                p = PROC_IMG_DIR / f"{uid}.jpg"
                if not p.exists():
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(p.read_bytes())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/save":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            rows = load_annotations()
            saved = None
            for r in rows:
                if r["uid"] == data["uid"]:
                    r["class_name"] = data["class_name"]
                    r["composite_damage"] = data["composite_damage"]
                    r["label_status"] = data["label_status"]
                    r["review_reason"] = data.get("review_reason", "")
                    r["notes"] = data.get("notes", "")
                    b = data.get("box")
                    if b:
                        cid = CLASS_TO_ID.get(r["class_name"], 0)
                        r["yolo"] = f"{cid} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
                        r["label_source"] = "manual_web"
                    apply_domain_rules(r)
                    saved = r
                    break
            save_annotations(rows)
            out = json.dumps(saved or {}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"브라우저에서 열기: http://127.0.0.1:{port}  (종료: Ctrl+C)")
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="라벨 상태 요약 출력")
    ap.add_argument("--export-preview", action="store_true", help="검토용 시각화 이미지를 results/label_review 에 저장")
    ap.add_argument("--web", action="store_true", help="웹 브라우저 기반 라벨 검토 도구 실행")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--gui", action="store_true", help="OpenCV 창 기반 검토 도구 실행")
    ap.add_argument("--set", metavar="UID_OR_FILENAME", help="CLI 로 특정 이미지 라벨 수정")
    ap.add_argument("--class", dest="cls", help="클래스 지정 (bag_normal 등)")
    ap.add_argument("--status", choices=["auto", "verified", "review", "rejected"])
    ap.add_argument("--bbox", help="정규화 cx,cy,w,h (예: 0.5,0.5,0.9,0.85)")
    ap.add_argument("--composite", type=int, choices=[0, 1], help="복합 파손 여부 (1 이면 box_tear 우선 적용)")
    ap.add_argument("--reason", help="검토/제외 사유")
    ap.add_argument("--notes", help="메모")
    args = ap.parse_args()

    if args.set:
        cli_update(args)
    if args.export_preview:
        export_preview()
    if args.summary or (not args.set and not args.export_preview and not args.web and not args.gui):
        print_summary()
    if args.web:
        run_web(args.port)
    elif args.gui:
        run_gui()


if __name__ == "__main__":
    main()
