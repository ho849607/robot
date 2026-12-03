"""Independent metrics require approved readiness; never evaluate training images as held out."""
import json,argparse
from pathlib import Path
V=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,default=V/'models/parcel_detector_experimental_best.pt');a=p.parse_args();r=json.loads((V/'reports/readiness.json').read_text())
 if not r.get('formal_ready'):
  result={'status':'BLOCKED','precision':None,'recall':None,'f1':None,'mAP50':None,'mAP50_95':None,'confusion_matrix':None,'reason':r['blockers']};(V/'reports/evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit('BLOCKED: independent evaluation readiness not satisfied; metrics are null, not zero')
 raise SystemExit('Fresh independent evaluation protocol and ground-truth adjudication required before enabling metrics')
if __name__=='__main__':main()
