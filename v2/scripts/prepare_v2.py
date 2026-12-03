import sys,json,hashlib,zipfile,unicodedata,stat,csv
from pathlib import Path,PurePosixPath
from collections import Counter
from PIL import Image,ImageOps,ImageDraw
import pillow_heif
pillow_heif.register_heif_opener()
P=Path('/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision'); V=P/'v2'; V.mkdir(exist_ok=True)
for d in ['raw_new','converted','reports','review','scripts','models']: (V/d).mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
# Snapshot every existing v1 file except mutable caches/environment; no overwrites.
snap={str(p.relative_to(P)):sha(p) for folder in ['raw_data','processed','scripts','models','dataset','dataset_parcel','reports','results'] for p in (P/folder).rglob('*') if p.is_file()}
if not (V/'reports/v1_snapshot.json').exists(): (V/'reports/v1_snapshot.json').write_text(json.dumps(snap,indent=2))
zpath=next(p for p in Path('/Users/choeseongho/Downloads').iterdir() if '20261202T022621Z' in p.name and p.suffix=='.zip')
entries=[]; exts={'.jpeg','.jpg','.heic','.png'}
with zipfile.ZipFile(zpath) as z:
 infos=z.infolist(); assert sum(i.file_size for i in infos)<3*1024**3
 for i in infos:
  n=unicodedata.normalize('NFC',i.filename); q=PurePosixPath(n)
  assert not q.is_absolute() and '..' not in q.parts and '\\' not in n and not stat.S_ISLNK(i.external_attr>>16)
  if i.is_dir() or '__MACOSX' in q.parts or q.suffix.lower() not in exts: continue
  dest=V/'raw_new'/q; dest.parent.mkdir(parents=True,exist_ok=True)
  payload=z.read(i)
  if dest.exists(): assert dest.read_bytes()==payload, 'Existing extraction differs: '+str(dest)
  else: dest.write_bytes(payload)
  entries.append((dest,n))
(V/'reports/zip_inventory.json').write_text(json.dumps({'zip':str(zpath),'sha256':sha(zpath),'counts':dict(Counter(p.suffix.lower() for p,n in entries))},ensure_ascii=False,indent=2))
old=sorted(p for p in (P/'raw_data/bag_normal').rglob('*') if p.suffix.lower() in exts)
items=[('new',p,n) for p,n in sorted(entries,key=lambda a:a[1])]+[('old',p,str(p.relative_to(P))) for p in old]
rows=[]
for k,(source,p,name) in enumerate(items):
 uid=f'{source}_{k+1:03d}'; im=ImageOps.exif_transpose(Image.open(p)); im=im.convert('RGB'); ow,oh=im.size; im.thumbnail((1600,1600)); im.save(V/'converted'/f'{uid}.jpg',quality=95)
 rows.append({'uid':uid,'source':source,'path':str(p),'name':name,'sha256':sha(p),'orig_w':ow,'orig_h':oh,'w':im.width,'h':im.height})
(V/'reports/inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
for start in range(0,len(rows),24):
 page=Image.new('RGB',(1200,1056),'#eeeeee'); d=ImageDraw.Draw(page)
 for j,r in enumerate(rows[start:start+24]):
  im=Image.open(V/'converted'/f"{r['uid']}.jpg");im.thumbnail((290,230));x=(j%4)*300;y=(j//4)*176
  im.thumbnail((290,148));page.paste(im,(x+(300-im.width)//2,y));d.text((x+5,y+151),r['uid'],fill='black')
 page.save(V/'review'/f'initial_{start//24+1:02d}.jpg')
print(json.dumps({'new':len(entries),'old':len(old),'v1_snapshot_files':len(snap),'v2':str(V)},ensure_ascii=False))
