"""V4 opt-in supervised inspection: label compliance and box condition are independent."""
from pathlib import Path
import time
import threading
import numpy as np

DETECT_NAMES={0:"box",1:"label_top",2:"label_side"}
BODY_NAMES={"box_normal","box_dent","box_tear","box_wet"}

def combine(label_status, body_status):
    if label_status=="NONCOMPLIANT" or body_status=="DEFECT": return "DEFECT"
    if label_status=="COMPLIANT" and body_status=="NORMAL": return "NORMAL"
    return "REVIEW"

def overlap_fraction(inner, outer):
    a,b,c,d=inner; x,y,z,w=outer
    return max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))/max(1,(c-a)*(d-b))

def label_verdict(kinds):
    kinds=set(kinds)
    if kinds=={"label_top"}: return "COMPLIANT","top_label"
    if kinds=={"label_side"}: return "NONCOMPLIANT","side_label"
    # Missing detections do not prove the label is missing; both detected is ambiguous.
    return "REVIEW","unknown"

class SupervisedInspector:
    def __init__(self, detector_path, condition_path, device):
        from ultralytics import YOLO
        self.device=device
        self.lock=threading.Lock()
        self.detector=YOLO(str(detector_path))
        if dict(self.detector.names)!=DETECT_NAMES: raise ValueError("Unexpected V4 detector class map")
        self.body=YOLO(str(condition_path)) if condition_path else None
        if self.body:
            names=set(self.body.names.values())
            if not names<=BODY_NAMES or "box_normal" not in names or len(names)<2:
                raise ValueError("Unexpected V4 condition class map")
    def inspect(self, frame, conf=.30):
        t0=time.perf_counter(); h,w=frame.shape[:2]
        with self.lock:
            pred=self.detector.predict(frame,imgsz=640,conf=max(.25,conf),device=self.device,verbose=False)[0]
            boxes=[]; labels=[]
            for b in pred.boxes:
                cls=DETECT_NAMES[int(b.cls.item())]
                x1,y1,x2,y2=map(float,b.xyxy[0].tolist())
                bbox=[max(0,x1),max(0,y1),min(w,x2),min(h,y2)]
                if bbox[2]<=bbox[0] or bbox[3]<=bbox[1]: continue
                rec=(bbox,float(b.conf.item()),cls)
                (boxes if cls=="box" else labels).append(rec)
            assigned=[[] for _ in boxes]
            for lb,score,kind in labels:
                if score<.5: continue
                matches=[i for i,(bb,_,_) in enumerate(boxes) if overlap_fraction(lb,bb)>=.80]
                if len(matches)==1: assigned[matches[0]].append((lb,score,kind))
            crops=[frame[int(b[1]):max(int(b[1])+1,int(b[3])),int(b[0]):max(int(b[0])+1,int(b[2]))] for b,_,_ in boxes]
            body_results=self.body.predict(crops,imgsz=224,device=self.device,verbose=False) if self.body and crops else [None]*len(crops)
            objects=[]
            for i,((bb,confidence,_),br) in enumerate(zip(boxes,body_results)):
                label_status,orientation=label_verdict(l[2] for l in assigned[i])
                probs={}; body_status="REVIEW"; body_class="UNVERIFIED"; reasons=[]
                if br is not None:
                    probs={str(br.names[k]):float(v) for k,v in enumerate(br.probs.data.cpu().tolist())}
                    body_class=max(probs,key=probs.get)
                    if probs[body_class]>=.80:
                        if body_class!="box_normal": body_status="DEFECT"
                        elif set(probs)==BODY_NAMES: body_status="NORMAL"
                        else: reasons.append("Some damage types are not trained; normal verdict withheld")
                else: reasons.append("Supervised condition model not loaded")
                if label_status=="REVIEW": reasons.append("Label not detected or conflicting; check visibility")
                reasons.append("Label: "+label_status+" / box: "+body_status+" "+body_class)
                status=combine(label_status,body_status)
                x1,y1,x2,y2=bb; cx=(x1+x2)/2; cy=(y1+y2)/2
                condition_class=body_class if body_status=="DEFECT" else "box_orientation" if label_status=="NONCOMPLIANT" else "box_normal" if status=="NORMAL" else "REVIEW"
                defect_reasons=([body_class] if body_status=="DEFECT" else [])+(["box_orientation"] if label_status=="NONCOMPLIANT" else [])
                objects.append(dict(object_id=i,**{"class":"parcel"},detector_class="box",confidence=confidence,bbox=bb,center_x=cx,center_y=cy,
                    coordinate_system="image_pixel",camera_coordinates=dict(coordinate_system="image_pixel",origin="top_left",units="px",bbox_xyxy=bb,center_x=cx,center_y=cy,width_px=x2-x1,height_px=y2-y1),
                    robot_coordinates=dict(coordinate_system="robot_base_mm",calibrated=False,x_mm=None,y_mm=None,z_mm=None),
                    condition=status,condition_class=condition_class,condition_verified=False,robot_ready=False,
                    label_status=label_status,orientation=orientation,appearance_condition=body_status,appearance_class=body_class,
                    normal_prob=probs.get("box_normal",0.0),defect_prob=sum(v for k,v in probs.items() if k!="box_normal"),class_probs=probs,
                    decision_reasons=reasons,defect_reasons=defect_reasons,damage_regions=[],analyzed_regions=[],
                    label_regions=[{"bbox":b,"confidence":sc,"label":k} for b,sc,k in assigned[i]]))
        return objects,(time.perf_counter()-t0)*1000
