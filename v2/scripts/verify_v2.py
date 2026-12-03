"""Integrity, leakage, label validity and fail-closed behavior checks."""
import json,hashlib,subprocess,sys
from pathlib import Path
from collections import Counter
V=Path(__file__).resolve().parents[1];P=V.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads((V/'reports/final_manifest.json').read_text());snap=json.loads((V/'reports/v1_snapshot.json').read_text());issues=[];cache_changes=[]
for name,digest in snap.items():
 p=P/name
 if not p.exists() or sha(p)!=digest:
  if '__pycache__' in p.parts:cache_changes.append(name)
  else:issues.append('v1 changed: '+name)
for r in rows:
 if sha(Path(r['path']))!=r['sha256']:issues.append('source changed: '+r['uid'])
assert not issues,issues
sets={s:{r['parcel_id'] for r in rows if r['split']==s} for s in ['train','val','test']}
assert all(sets[a].isdisjoint(sets[b]) for a,b in [('train','val'),('train','test'),('val','test')])
files={s:{p.stem for p in (V/'dataset_parcel/images'/s).glob('*.jpg')} for s in sets}
for r in rows:
 actual=r['uid'] in files[r['split']];assert actual==(r['eligibility']!='HOLD')
 if actual:
  line=(V/'dataset_parcel/labels'/r['split']/(r['uid']+'.txt')).read_text().split();assert len(line)==5 and line[0]=='0';x,y,w,h=map(float,line[1:]);assert w>0 and h>0 and x-w/2>=-1e-5 and y-h/2>=-1e-5 and x+w/2<=1.00001 and y+h/2<=1.00001
assert len(rows)==213 and sum('v1_processed_alias' in r for r in rows)==8
for args in [['--task','parcel'],['--task','defect'],['--task','defect','--experimental']]:
 p=subprocess.run([sys.executable,str(V/'scripts/train_v2.py'),*args],capture_output=True,text=True);assert p.returncode!=0 and 'BLOCKED' in p.stdout+p.stderr
from infer_v2 import interpret
assert interpret('parcel',.99,False)[0]=='UNDETERMINED'
assert interpret('bag_normal',.99,False)[0]=='UNDETERMINED'
assert interpret('bag_normal',.99,True)==('NORMAL',(0,255,0))
assert interpret('box_tear',.99,True)==('DEFECT',(0,0,255))
assert interpret('box_normal',.25,True)[0]=='UNDETERMINED'
from train_v2 import ExperimentalTrainer,EmptyLoader
class Trap:
 def __call__(self,*a,**k):raise AssertionError('validation must never be called')
t=object.__new__(ExperimentalTrainer);t.tloss={'box_loss':1.0,'cls_loss':2.0,'dfl_loss':.5};t.best_fitness=None;t.validator=Trap()
metrics,fit=t.validate();assert metrics=={} and fit==-3.5
empty=t.get_dataloader('not-a-validation-directory',mode='val');assert isinstance(empty,EmptyLoader) and len(empty.dataset)==0
result={'status':'PASS','v1_files_unchanged':len(snap)-len(cache_changes),'regenerated_python_cache_files':cache_changes,'source_images_unchanged':len(rows),'parcel_overlap':False,'sha256_duplicate_count':sum(bool(r['duplicate_of']) for r in rows),'split_counts':{s:len(files[s]) for s in files},'preserved_v1_derivative_aliases':8,'formal_and_defect_gate':'BLOCKED_AS_EXPECTED','experimental_validation_not_called':True,'condition_color_contract':'PASS','live_camera':'NOT_TESTED_BY_THIS_SCRIPT','independent_performance':'NOT_EVALUATED'}
(V/'reports/verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
