import json,csv,shutil,hashlib
from collections import Counter
from pathlib import Path
import cv2,numpy as np,imagehash,yaml
from PIL import Image,ImageDraw
from review_corrections import BOXES,MASKS
V=Path(__file__).resolve().parents[1];P=V.parent
rows=json.loads((V/'reports/analysis.json').read_text());boxes=[list(map(int,s.split())) for s in BOXES.strip().split(';')];assert len(boxes)==141,len(boxes)
for d in ['masked','training_images','review/final_labels','review/final_sheets']:(V/d).mkdir(exist_ok=True)
# Eight preserved v1 derivatives are provenance aliases, not eight extra independent images.
v1=list(csv.DictReader((P/'processed/manifest.csv').open()));anns={r['uid']:r for r in csv.DictReader((P/'processed/annotations.csv').open())};aliases={r['sha256']:r for r in v1 if r['uid'] in anns}
masks={};ann=[];pairs=[]
for r in rows:
 uid=r['uid'];n=int(uid.split('_')[1]);im=cv2.imread(str(V/'converted'/f'{uid}.jpg'));h,w=im.shape[:2]
 if r['source']=='new':
  b=boxes[n-1];r['parcel_id_status']='user_confirmed_three_boxes_visual_sequence_mapping';rects=[MASKS[n]] if n in MASKS else [];r['bbox_source']='auto_cv_then_assistant_visual_correction';r['class_status']='REVIEW';r['class_reason']='Visual inspection: folds, tape seams and worn corners need damage adjudication; not assigned from filename'
 else:
  if n<=163:b=[0,30,1000,990];rects=[[320,230,810,710]]
  elif n<=174:b=[110,180,980,940];rects=[]
  elif n<=184:b=[0,0,950,930];rects=[[240,200,680,650]]
  elif n<=202:b=[0,20,930,950];rects=[]
  elif n<=211:b=[0,120,1000,900];rects=[]
  elif n==212:b=[0,100,1000,950];rects=[[340,250,800,640]]
  else:b=[0,100,1000,960];rects=[[260,250,790,730]]
  r['bbox_source']='auto_cv_then_assistant_visual_correction';r['class_status']='USER_SUPPLIED_NORMAL'
  if r['sha256'] in aliases:r['v1_processed_alias']=aliases[r['sha256']]['uid']
 bbox=[round(b[0]*w/1000),round(b[1]*h/1000),round(b[2]*w/1000),round(b[3]*h/1000)];r['bbox_xyxy']=bbox
 pixrects=[]
 for z in rects:
  a,c,d,e=[round(z[k]*([w,h,w,h][k])/1000) for k in range(4)];a=max(0,a-24);c=max(0,c-24);d=min(w,d+24);e=min(h,e+24);im[c:e,a:d]=127;pixrects.append([a,c,d,e])
 cv2.imwrite(str(V/'masked'/f'{uid}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,95])
 # Only remove background bag pixels outside the main object rectangle. Any remaining
 # suspected background parcel is a visual review hold, never a false-negative target.
 bgrects=[]
 if r['source']=='new':
  # Explicit context exclusion: horizontal top strip + right context above object midline.
  # Keep main bbox with a small margin; review below checks whether background is fully removed.
  x1,y1,x2,y2=bbox;cut=max(0,y1-12);im[:cut]=127;bgrects.append([0,0,w,cut])
  xr=min(w,x2+12)
  if xr<w:im[:max(cut,int(h*.42)),xr:]=127;bgrects.append([xr,0,w,max(cut,int(h*.42))])
 if r['source']=='new' and n<=93:
  poly=([[650,0],[1000,0],[1000,220],[880,210]] if 29<=n<=43 else [[600,0],[1000,0],[1000,390],[850,360]])
  poly=np.array([[round(x*w/1000),round(y*h/1000)] for x,y in poly],np.int32);cv2.fillPoly(im,[poly],(127,127,127))
  bgrects.append({'polygon':poly.tolist()})
 r['background_handling']='context_mask_review' if r['source']=='new' else 'single_parcel'
 cv2.imwrite(str(V/'training_images'/f'{uid}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,95])
 masks[uid]={'rects':pixrects,'status':'ASSISTANT_VISUAL_CORRECTED_PENDING_FINAL_CHECK','background_rects':bgrects,'method':'solid_gray','ocr_text_saved':False}
 r['label_status']='ASSISTANT_VISUAL_REVIEW_EXPERIMENTAL';r['split']={'bag_001':'train','box_001':'train','box_002':'val','box_003':'test'}[r['parcel_id']]
 vis=im.copy();cv2.rectangle(vis,tuple(bbox[:2]),tuple(bbox[2:]),(0,255,255),5);cv2.imwrite(str(V/'review/final_labels'/f'{uid}.jpg'),vis)
 ann.append(r)
for i,a in enumerate(rows):
 for b in rows[i+1:]:
  dist=int(imagehash.hex_to_hash(a['phash'])-imagehash.hex_to_hash(b['phash']))
  if dist<=6:pairs.append({'a':a['uid'],'b':b['uid'],'hamming':dist,'action':'KEEP_DIFFERENT_VIEWS','same_parcel':a['parcel_id']==b['parcel_id']})
(V/'reports/near_duplicates.json').write_text(json.dumps(pairs,indent=2));(V/'reports/pii_masks_reviewed.json').write_text(json.dumps(masks,indent=2));(V/'reports/reviewed_annotations.json').write_text(json.dumps(ann,ensure_ascii=False,indent=2))
for start in range(0,len(rows),20):
 page=Image.new('RGB',(1500,1500),'white');d=ImageDraw.Draw(page)
 for j,r in enumerate(rows[start:start+20]):
  im=Image.open(V/'review/final_labels'/f"{r['uid']}.jpg");im.thumbnail((365,267));x=j%4*375;y=j//4*300;page.paste(im,(x+(375-im.width)//2,y));d.text((x+5,y+272),r['uid']+' '+r['split'],fill='black')
 page.save(V/'review/final_sheets'/f'{start//20+1:02d}.jpg')
print('Reviewed annotations prepared',len(ann),'near pairs',len(pairs))
