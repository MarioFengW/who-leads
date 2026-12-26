from demo_data import *
from event_model import *
import json
root=Path.home()/'rf_logs'
cfg=json.loads((root/'event-arrival-01/fit/run.json').read_text())
base=load_base(cfg['config']['checkpoint'],'cpu')
for target in ['arrival','command']:
 net,meta=load_net(root/f'event-{target}-01/fit/best.pt',base,0,cfg['checkpoint'])
 own,other=[zarr.open(meta['config'][k],'r') for k in ['arm0','arm1']]
 ends=meta['ends']
 confusion=np.zeros((3,5),int); before=[]; early=[];after=[]; grouped=[]
 with torch.no_grad():
  for e in meta['validation']:
   s=slice(ends[e-1] if e else 0,ends[e])
   a=own['data/action'][s]; b=other['data/action'][s]
   imgs=pixels(torch.from_numpy(own['data/head_camera'][s]))
   pos=base.normalizer['agent_pos'].normalize(torch.from_numpy(a))
   t=torch.arange(3,len(a)-5);h=t[:,None]+torch.arange(-2,1)
   y=event_labels(b,target)[t]; preds=net(imgs[h],pos[h-1]).argmax(1).numpy()
   np.add.at(confusion,(y,preds),1)
   i=np.where(y==1)[0][0]+1
   before.extend((y[:i]==preds[:i])[y[:i]>0]); after.extend((y[i:]==preds[i:])[y[i:]>0])
   early.append(int(np.any(preds[i-5:i-1]==2)))
   grouped.append((e, (preds[y>0]==y[y>0]).mean()))
 print(target,confusion,'before',sum(before),len(before),'after',sum(after),len(after),'any 2-5',sum(early),'avg per episode',np.mean([x[1] for x in grouped]))
