import sys,json,csv,hashlib
from pathlib import Path
from collections import Counter
import cv2,numpy as np,imagehash
from PIL import Image,ImageDraw
V=Path(__file__).resolve().parents[1];P=V.parent;sys.path.insert(0,str(P/'scripts'))
from autolabel import cv_bbox
rows=json.loads((V/'reports/inventory.json').read_text()); seen={};pairs=[]
cv2.setNumThreads(2);cv2.setRNGSeed(42)
for i,r in enumerate(rows):
 im=cv2.imread(str(V/'converted'/f"{r['uid']}.jpg"));h,w=im.shape[:2];g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 r['blur']=round(cv2.Laplacian(cv2.resize(g,(640,640)),cv2.CV_64F).var(),2);r['overexposed']=round(float(np.mean(g>250)),4);r['underexposed']=round(float(np.mean(g<5)),4);r['quality_status']='REVIEW' if r['blur']<45 or r['overexposed']>.25 or r['underexposed']>.4 else 'PASS_HEURISTIC'
 r['phash']=str(imagehash.phash(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))));r['duplicate_of']=seen.get(r['sha256'],'');seen.setdefault(r['sha256'],r['uid'])
 n=int(r['uid'].split('_')[1]);r['parcel_id']='bag_001' if r['source']=='old' else 'box_001' if n<=43 else 'box_002' if n<=95 else 'box_003';r['parcel_id_status']='existing_source' if r['source']=='old' else 'visual_provisional'
 r['class_name']='bag_normal' if r['source']=='old' else 'REVIEW';r['class_id']=0 if r['source']=='old' else None
 r['class_reason']='User supplied normal bags; natural wrinkles not defects' if r['source']=='old' else 'Visible box; damage classification pending detailed review'
 # Remove upper context with the background bag from candidate-generation ROI, retain original coordinates.
 off=int(h*.27) if r['source']=='new' else 0
 box,score,flags=cv_bbox(im[off:]);r['auto_bbox']=[round(box[0]),round(box[1]+off),round(box[2]),round(box[3]+off)] if box else None;r['auto_score']=score;r['auto_flags']=flags
 print(r['uid'],flush=True)
for i,a in enumerate(rows):
 for b in rows[i+1:]:
  dist=imagehash.hex_to_hash(a['phash'])-imagehash.hex_to_hash(b['phash'])
  if dist<=6:pairs.append({'a':a['uid'],'b':b['uid'],'hamming':int(dist),'action':'KEEP_VIEW_REVIEW'})
(V/'reports/analysis.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));(V/'reports/near_duplicates.json').write_text(json.dumps(pairs,indent=2))
for start in range(0,len(rows),20):
 page=Image.new('RGB',(1500,1500),'white');d=ImageDraw.Draw(page)
 for j,r in enumerate(rows[start:start+20]):
  im=Image.open(V/'converted'/f"{r['uid']}.jpg");dr=ImageDraw.Draw(im)
  if r['auto_bbox']:dr.rectangle(r['auto_bbox'],outline='red',width=8)
  im.thumbnail((360,265));x=j%4*375;y=j//4*300;page.paste(im,(x+(375-im.width)//2,y));d.text((x+5,y+270),r['uid']+' '+str(r['auto_flags']),fill='black')
 page.save(V/'review'/f'auto_{start//20+1:02d}.jpg')
print(Counter(r['parcel_id'] for r in rows))
