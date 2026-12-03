import json,csv,shutil,hashlib
from pathlib import Path
from collections import Counter
import yaml
V=Path(__file__).resolve().parents[1];rows=json.loads((V/'reports/reviewed_annotations.json').read_text())
# Remaining background-bag fragments / uncertain object-boundary occlusion after masking.
HOLD={17,18,19,21,22,23,26,27,33,34,36,37,38,41,42,43}
D=V/'dataset_parcel';assert not D.exists(),'Dataset already finalized: create a new version to avoid stale files'
for split in ['train','val','test']:
 for kind in ['images','labels']:(D/kind/split).mkdir(parents=True,exist_ok=True)
counts=Counter();class_counts=Counter();parcel=Counter();held=[];mask=json.loads((V/'reports/pii_masks_reviewed.json').read_text())
for r in rows:
 n=int(r['uid'].split('_')[1]);reasons=[]
 if r['source']=='new' and n in HOLD:reasons.append('background_parcel_fragment_or_context_mask_boundary_REVIEW')
 if r['quality_status']=='REVIEW':reasons.append('blur_heuristic_REVIEW')
 if r['duplicate_of']:reasons.append('SHA256_duplicate')
 r['eligibility']='HOLD' if reasons else 'EXPERIMENTAL_ONLY';r['hold_reasons']=';'.join(reasons);r['pii_status']='ASSISTANT_VISUAL_REVIEWED_SOLID_MASK';mask[r['uid']]['status']=r['pii_status']
 if r['source']=='new':r['class_reason']={'box_001':'Fold lines and corner compression; defect vs normal fold requires adjudication','box_002':'Tape remnants, adhesive marks and edge folds; no forced tear classification','box_003':'Flap/seam opening and creases; closure condition vs actual tear uncertain'}[r['parcel_id']]
 parcel[r['parcel_id']]+=1;class_counts[r['class_name']]+=1
 if reasons:held.append({'uid':r['uid'],'split_reserved':r['split'],'reasons':reasons});continue
 split=r['split'];uid=r['uid'];shutil.copy2(V/'training_images'/f'{uid}.jpg',D/'images'/split/f'{uid}.jpg');x1,y1,x2,y2=r['bbox_xyxy'];w,h=r['w'],r['h'];assert 0<=x1<x2<=w and 0<=y1<y2<=h
 line=f'0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n';(D/'labels'/split/f'{uid}.txt').write_text(line);counts[split]+=1
(D/'data.yaml').write_text(yaml.safe_dump({'path':str(D),'train':'images/train','val':'images/val','test':'images/test','names':{0:'parcel'}}))
(V/'classes.yaml').write_text(yaml.safe_dump({'names':{0:'bag_normal',1:'bag_tear',2:'box_normal',3:'box_dent',4:'box_tear'}}))
groups={s:sorted({r['parcel_id'] for r in rows if r['split']==s}) for s in ['train','val','test']};assert all(set(groups[a]).isdisjoint(groups[b]) for a,b in [('train','val'),('train','test'),('val','test')])
ready={'formal_ready':False,'defect_ready':False,'eligible_images':counts['train'],'mode':'experimental','images_per_split':dict(counts),'groups_per_split':groups,'zero_parcel_id_overlap':True,'requested_ratio':[.7,.15,.15],'raw_images_per_split':dict(Counter(r['split'] for r in rows)),'actual_eligible_ratio':{s:round(counts[s]/sum(counts.values()),4) for s in counts},'hold_images':held,'class_counts':{c:class_counts[c] for c in ['bag_normal','bag_tear','box_normal','box_dent','box_tear','REVIEW']},'parcel_counts':dict(parcel),'blockers':['Only four main physical parcels, one bag; no independent bag validation/test','Annotation correction is assistant visual review, not independently adjudicated ground truth','New box damage classes remain REVIEW; no confirmed defect examples','One capture environment and extensive privacy/context masking; domain generalization not established'],'evaluation':'NOT_RUN','metrics':None}
(V/'reports/readiness.json').write_text(json.dumps(ready,ensure_ascii=False,indent=2));(V/'reports/final_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));(V/'reports/pii_masks_reviewed.json').write_text(json.dumps(mask,indent=2))
keys=['uid','source','name','sha256','parcel_id','parcel_id_status','split','eligibility','hold_reasons','class_name','class_id','class_status','class_reason','blur','overexposed','underexposed','quality_status','duplicate_of','phash','pii_status','bbox_xyxy','bbox_source','v1_processed_alias']
with (V/'reports/manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
with (V/'reports/parcel_counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['parcel_id','raw_images','eligible','split','damage_class']);
 for p in parcel:
  pr=[r for r in rows if r['parcel_id']==p];w.writerow([p,len(pr),sum(r['eligibility']!='HOLD' for r in pr),pr[0]['split'],pr[0]['class_name']])
print(json.dumps(ready,ensure_ascii=False,indent=2))
