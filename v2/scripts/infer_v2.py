"""Local file/camera inference; pixel coordinates are NOT robot coordinates."""
import os,json,argparse,time
from pathlib import Path
V=Path(__file__).resolve().parents[1];os.environ['YOLO_CONFIG_DIR']=str(V.parent/'.ultralytics')
import cv2
from ultralytics import YOLO
NORMAL={'bag_normal','box_normal'};DEFECT={'bag_tear','box_dent','box_tear'}
def interpret(name,conf,defect_ready=False,review_conf=.55):
    if not defect_ready or name not in NORMAL|DEFECT or conf<review_conf:return 'UNDETERMINED',(0,255,255)
    return ('NORMAL',(0,255,0)) if name in NORMAL else ('DEFECT',(0,0,255))
def process(model,frame,conf,device,source,defect_ready=False):
    h,w=frame.shape[:2];result=model.predict(frame,conf=conf,imgsz=640,device=device,verbose=False)[0];vis=frame.copy();objects=[]
    for b in result.boxes:
        x1,y1,x2,y2=map(float,b.xyxy[0]);score=float(b.conf);name=result.names[int(b.cls)];status,color=interpret(name,score,defect_ready);cx=(x1+x2)/2;cy=(y1+y2)/2
        kind='bag' if name.startswith('bag_') else 'box' if name.startswith('box_') else 'parcel (type unknown)'
        objects.append({'type':kind,'class_name':name,'bbox_xyxy_px':[round(v,2) for v in [x1,y1,x2,y2]],'confidence':round(score,5),'center_px':{'x':round(cx,2),'y':round(cy,2)},'condition':status,'robot_coordinates':None})
        cv2.rectangle(vis,(round(x1),round(y1)),(round(x2),round(y2)),color,3);cv2.circle(vis,(round(cx),round(cy)),5,color,-1)
        label=f'{kind} {score:.2f} X={cx:.0f} Y={cy:.0f} {status}';cv2.putText(vis,label,(max(5,round(x1)),max(50,round(y1)-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
    cv2.rectangle(vis,(0,0),(w,35),(0,0,0),-1);cv2.putText(vis,'EXPERIMENTAL | condition UNDETERMINED | pixel coordinates only',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,255,255),1)
    return vis,{'schema_version':'2.0','frame_status':'OBJECTS_DETECTED' if objects else 'NO_DETECTION','source':source,'timestamp_unix':time.time(),'image_size_px':{'width':w,'height':h},'coordinate_frame':'camera_image_pixels','robot_calibration_required':True,'defect_model_trained':defect_ready,'evaluation_status':'EXPERIMENTAL_NOT_VALIDATED','objects':objects}
def main():
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--source',type=Path);g.add_argument('--camera',type=int);ap.add_argument('--weights',type=Path,default=V/'models/parcel_detector_experimental_best.pt');ap.add_argument('--device',default='mps');ap.add_argument('--conf',type=float,default=.25);ap.add_argument('--no-gui',action='store_true');ap.add_argument('--max-frames',type=int,default=0);ap.add_argument('--output',type=Path,default=V/'inference');a=ap.parse_args()
    if not a.weights.is_file():raise SystemExit(f'Weights missing: {a.weights}')
    model=YOLO(str(a.weights));a.output.mkdir(parents=True,exist_ok=True)
    # v2 ships only an object detector; no filename-based defect activation.
    with (a.output/'detections.jsonl').open('w') as out:
        if a.source is not None:
            files=sorted(a.source.glob('*.jpg')) if a.source.is_dir() else [a.source]
            for p in files:
                frame=cv2.imread(str(p))
                if frame is None:raise ValueError(f'Cannot read {p}')
                vis,row=process(model,frame,a.conf,a.device,p.name);cv2.imwrite(str(a.output/p.name),vis);out.write(json.dumps(row)+'\n')
            print(f'Inferred {len(files)} files; results: {a.output}')
        else:
            cap=cv2.VideoCapture(a.camera);count=0
            if not cap.isOpened():raise SystemExit('CAMERA_NOT_AVAILABLE: enable camera permission / connect camera')
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok:raise RuntimeError('CAMERA_FRAME_READ_FAILED')
                    vis,row=process(model,frame,a.conf,a.device,f'camera:{a.camera}');out.write(json.dumps(row)+'\n');out.flush();print(json.dumps(row),flush=True);count+=1
                    if not a.no_gui:
                        cv2.imshow('ParcelVision v2 - q: quit',vis)
                        if cv2.waitKey(1)&255==ord('q'):break
                    if a.max_frames and count>=a.max_frames:cv2.imwrite(str(a.output/'camera_last.jpg'),vis);break
            finally:cap.release();cv2.destroyAllWindows()
if __name__=='__main__':main()
