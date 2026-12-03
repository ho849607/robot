from collections import Counter
import json
from pathlib import Path
from PIL import Image,ImageDraw
V=Path(__file__).resolve().parents[1]
rows=json.loads((V/'reports/analysis.json').read_text())
for start in range(0,len(rows),20):
 page=Image.new('RGB',(1500,1500),'white');d=ImageDraw.Draw(page)
 for j,r in enumerate(rows[start:start+20]):
  im=Image.open(V/'converted'/f"{r['uid']}.jpg");dr=ImageDraw.Draw(im)
  if r['auto_bbox']:dr.rectangle(r['auto_bbox'],outline='red',width=8)
  im.thumbnail((360,265));x=j%4*375;y=j//4*300;page.paste(im,(x+(375-im.width)//2,y));d.text((x+5,y+270),r['uid']+' '+str(r['auto_flags']),fill='black')
 page.save(V/'review'/f'auto_{start//20+1:02d}.jpg')
print(Counter(r['parcel_id'] for r in rows))
