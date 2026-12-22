import sys,json,math,time
import numpy as np, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
R='/tmp2/b13902044/rpl/who-leads/results/rolecarry/diag/'; sys.path[:0]=[R+'Z_demo_suite',R+'V3_scorecard']
import suite
def job(j):
    name,task,i,seat=j
    s=suite._subject(name,'comply' if name=='comply' else f'results/rolecarry/checkpoints/{name}/final.pt')
    H=suite._S['om'].HOLDER; log=[]; a0=type(s).act.__get__(s)
    def act(v):
        a=np.asarray(a0(v),float); p=H.get('partner'); x=np.asarray(v.bar_mat[:2,0],float); x/=max(np.hypot(*x),1e-9); y=np.array((-x[1],x[0])); w=np.clip(a[0],-1,1)*x+np.clip(a[1],-1,1)*y
        log.append((float(p.t),*map(float,p.rw_dir),*map(float,w),*map(float,p.last_cmd[:2]),float(np.linalg.norm(v.wrench[:3])),*map(float,np.asarray(v.bar_lin_vel[:2])/.5),float(s.role()[0]) if name!='comply' else 0.)); return a
    s.act=act
    k=('T1','T4','T8').index(task)
    o=suite._job(dict(name=name,spec='comply' if name=='comply' else f'results/rolecarry/checkpoints/{name}/final.pt',row='random_walk',task=task,i=i,seat=seat,key=1,pool=16,rng_seed=7+1000*k+i))
    return dict(name=name,task=task,i=i,seat=seat,out=o['outcome'],time=o['time'],log=np.round(log,3).tolist())
if __name__=='__main__':
    J=[(n,t,i,s) for n in('P3S_s72','P3S_s78','comply') for t in('T1','T4','T8') for i in range(8) for s in(0,1)]
    t=time.time()
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn'),initializer=suite._init) as ex: L=list(ex.map(job,J,chunksize=2))
    json.dump(L,open(sys.argv[1],'w')); print('rw',len(L),round(time.time()-t),'s')
