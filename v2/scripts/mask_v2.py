import json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
V=Path(__file__).resolve().parents[1];rows=json.loads((V/'reports/inventory.json').read_text());ocr=json.loads((V/'reports/ocr_regions.json').read_text());(V/'masked').mkdir(exist_ok=True);masks={}
for r in rows:
 uid=r['uid'];im=cv2.imread(str(V/'converted'/f'{uid}.jpg'));h,w=im.shape[:2];rects=[];central=[]
 for b in ocr.get(uid,[]):
  x1,y1,x2,y2=b
  rects.append([max(0,int(x1*w)-15),max(0,int(y1*h)-15),min(w,int(x2*w)+15),min(h,int(y2*h)+15)])
  if .15<(x1+x2)/2<.85 and .28<(y1+y2)/2<.88:central.append(b)
 if central:
  rects.append([max(0,int(min(b[0] for b in central)*w)-30),max(0,int(min(b[1] for b in central)*h)-30),min(w,int(max(b[2] for b in central)*w)+30),min(h,int(max(b[3] for b in central)*h)+30)])
 # Cover complete bright label components touching text, including barcodes and blank margins.
 hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);white=cv2.inRange(hsv,(0,0,150),(180,85,255));white=cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8));cnts,_=cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 for c in cnts:
  x,y,bw,bh=cv2.boundingRect(c)
  if bw*bh<.001*w*h or bw*bh>.35*w*h:continue
  if any(max(x,a)<min(x+bw,cx) and max(y,b)<min(y+bh,cy) for a,b,cx,cy in rects):rects.append([max(0,x-12),max(0,y-12),min(w,x+bw+12),min(h,y+bh+12)])
 for x1,y1,x2,y2 in rects:im[y1:y2,x1:x2]=127
 cv2.imwrite(str(V/'masked'/f'{uid}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,95]);masks[uid]={'rects':rects,'method':'local_Apple_Vision_text_barcode_and_label_region_solid_mask','status':'AUTO_REVIEW_PENDING','ocr_text_saved':False}
(V/'reports/pii_masks.json').write_text(json.dumps(masks,indent=2))
for start in range(0,len(rows),20):
 page=Image.new('RGB',(1500,1500),'white');d=ImageDraw.Draw(page)
 for j,r in enumerate(rows[start:start+20]):
  im=Image.open(V/'masked'/f"{r['uid']}.jpg");im.thumbnail((365,267));x=j%4*375;y=j//4*300;page.paste(im,(x+(375-im.width)//2,y));d.text((x+5,y+272),r['uid'],fill='black')
 page.save(V/'review'/f'masked_{start//20+1:02d}.jpg')
print('Masked',len(rows))
