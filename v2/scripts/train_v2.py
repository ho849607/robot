"""Strict, isolated v2 training. Experimental mode never evaluates train as validation."""
import os,json,argparse,shutil,sys
from pathlib import Path
V=Path(__file__).resolve().parents[1];P=V.parent
os.environ['YOLO_CONFIG_DIR']=str(P/'.ultralytics');os.environ['MPLCONFIGDIR']=str(V/'.cache')
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import strip_optimizer
class EmptyDataset:
    labels=[]
    def __len__(self):return 0
class EmptyLoader:
    dataset=EmptyDataset()
    def __len__(self):return 0
    def __iter__(self):return iter(())
class ExperimentalTrainer(DetectionTrainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.add_callback("on_train_epoch_end",lambda trainer: trainer.update_training_fitness())
    def update_training_fitness(self):
        self.metrics,self.fitness=self.validate()
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        if mode=='val':return EmptyLoader()
        return super().get_dataloader(dataset_path,batch_size,rank,mode)
    def validate(self):
        fitness=-sum(float(v) for v in self.label_loss_items(self.tloss).values())
        if self.best_fitness is None or fitness>self.best_fitness:self.best_fitness=fitness
        return {},fitness
    def final_eval(self):
        for p in (self.last,self.best):
            if p.exists():strip_optimizer(p)
        self.metrics={}
    def save_metrics(self,metrics):
        # No zero placeholders that could be mistaken for measured validation metrics.
        super().save_metrics({k:v for k,v in metrics.items() if not k.startswith(('metrics/','val/'))})
    def plot_metrics(self):
        import pandas as pd
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        d=pd.read_csv(self.csv);d.columns=d.columns.str.strip();fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,col in zip(axes,['train/box_loss','train/cls_loss','train/dfl_loss']):ax.plot(d['epoch'],d[col]);ax.set(title=col,xlabel='Epoch');ax.grid(alpha=.3)
        fig.suptitle('EXPERIMENTAL - training loss only; independent evaluation NOT RUN');fig.tight_layout();fig.savefig(self.save_dir/'loss.png',dpi=160);plt.close(fig)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experimental',action='store_true');ap.add_argument('--task',choices=['parcel','defect'],default='parcel');ap.add_argument('--epochs',type=int,default=50);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--device',default='mps');ap.add_argument('--name',default='parcel_v2_experimental');ap.add_argument('--resume',type=Path);a=ap.parse_args()
    readiness=json.loads((V/'reports/readiness.json').read_text())
    if a.task=='defect':raise SystemExit('BLOCKED: stage 2 requires an adjudicated five-class dataset and independent class coverage; currently unavailable')
    if not a.experimental and not readiness['formal_ready']:raise SystemExit('BLOCKED: independent identities, annotations and validation not fully confirmed; use --experimental for pipeline validation only')
    if a.experimental and a.task!='parcel':raise SystemExit('Experimental bypass is allowed only for stage 1 parcel detection')
    assert readiness['eligible_images']>0
    model=YOLO(str(a.resume or P/'models/yolo11n.pt'))
    kwargs=dict(data=str(V/'dataset_parcel/data.yaml'),epochs=a.epochs,imgsz=640,batch=a.batch,workers=0,seed=42,device=a.device,project=str(V/'runs'),name=a.name,exist_ok=False,patience=0,val=not a.experimental,plots=True,cache=False,amp=False,deterministic=True,degrees=10,translate=.08,scale=.25,fliplr=.5,flipud=0,mosaic=0,mixup=0,erasing=0,close_mosaic=0,save=True,save_period=10)
    if a.resume:kwargs['resume']=True
    model.train(trainer=ExperimentalTrainer if a.experimental else DetectionTrainer,**kwargs)
    run=Path(model.trainer.save_dir);best=run/'weights/best.pt';last=run/'weights/last.pt'
    for src,name in [(best,'parcel_detector_experimental_best.pt'),(last,'parcel_detector_experimental_last.pt')]:
        if src.exists():shutil.copy2(src,V/'models'/name)
    meta={'mode':'experimental' if a.experimental else 'formal','task':a.task,'completed_epochs':model.trainer.epoch+1,'requested_epochs':a.epochs,'device':a.device,'batch':model.trainer.batch_size,'imgsz':640,'workers':0,'seed':42,'torch':torch.__version__,'run':str(run),'best_selection':'minimum training loss; not independent validation','independent_evaluation':'NOT_RUN','defect_model_trained':False}
    (V/'reports/training.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta))
if __name__=='__main__':main()
