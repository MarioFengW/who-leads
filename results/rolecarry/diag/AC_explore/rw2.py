import sys,json,math,time,collections
import numpy as np, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
R='/tmp2/b13902044/rpl/who-leads/results/rolecarry/diag/'; sys.path[:0]=[R+'Z_demo_suite',R+'V3_scorecard']
import suite
def dist(sh,q):
    c=np.asarray(sh.center,float); v=q-c
    if sh.type=='cylinder': return float(np.hypot(*v)-sh.radius)
    y=sh.yaw or 0.; r=np.array(((math.cos(y),math.sin(y)),(-math.sin(y),math.cos(y))))@v; e=np.abs(r)-np.asarray(sh.half); return float(np.hypot(*np.maximum(e,0))+min(max(e),0))
def job(j):
    from who_leads.envs.tidycarry.scene import test_scenes
    name,task,i,seat=j; ck=f'results/rolecarry/checkpoints/{name}/final.pt'; s=suite._subject(name,ck); H=suite._S['om'].HOLDER; a0=type(s).act.__get__(s); log=[]
    sc=test_scenes(task,16,key=1)[i]
    def act(v):
        a=np.clip(np.asarray(a0(v),float),-1,1); p=H['partner']; x=np.asarray(v.bar_mat[:2,0],float); x/=np.hypot(*x); y=np.array((-x[1],x[0])); b=np.asarray(v.bar_pos[:2],float)
        cl=[]
        for q in(b-.8*x,b+.8*x,b): cl.append(min([dist(o,q) for o in (*sc.obstacles,*sc.walls)]+[q[0],14-q[0],q[1],10-q[1]]))
        f=v.wrench; log.append((cl[0],cl[1],cl[2],*(a[0]*x+a[1]*y),a[2],*p.last_cmd,float(np.linalg.norm(f[:3])),float(f[:2]@x),float(f[:2]@y),float(np.linalg.norm(f[3:])),float(v.bar_ang_vel[2]),float(np.hypot(*v.bar_lin_vel[:2])))); return a
    s.act=act; k=('T1','T4','T8').index(task)
    o=suite._job(dict(name=name,spec=ck,row='random_walk',task=task,i=i,seat=seat,key=1,pool=16,rng_seed=7+1000*k+i))
    return dict(j=j,out=o['outcome'],time=o['time'],touch=o['touch_count'],log=np.round(log,3).tolist())
if __name__=='__main__':
    L0=json.load(open(sys.argv[1])); P=[e for e in L0 if e['name']!='comply']
    J=[(e['name'],e['task'],e['i'],e['seat']) for e in P if e['out']=='detach']+[(e['name'],e['task'],e['i'],e['seat']) for e in P if e['out']=='timeout'][:20]
    t=time.time()
    with ProcessPoolExecutor(10,mp_context=mp.get_context('spawn'),initializer=suite._init) as ex: L=list(ex.map(job,J))
    print(len(L),round(time.time()-t),'s',collections.Counter(e['out'] for e in L))
    B=np.concatenate([np.array(e['log']) for e in L if e['out']=='timeout']); print('CONTROL steps in surviving episodes: own-end <0.5 m %.2f, partner-end <0.5 m %.2f, any <0.5 %.2f; |turn cmd| own %.2f; bar yaw rate %.2f'%(np.mean(B[:,0]<.5),np.mean(B[:,1]<.5),np.mean(B[:,:2].min(1)<.5),np.mean(abs(B[:,5])),np.mean(abs(B[:,13]))))
    n=c=0
    for e in L:
        if e['out']!='detach': continue
        a=np.array(e['log']); z=a[-10:]; w=z[:,3:5]; p=z[:,6:8]; m=lambda q:q.mean(0)
        cs=float(m(w)@m(p)/max(np.hypot(*m(w))*np.hypot(*m(p)),1e-6)); near=z[:,:2].min(0); n+=1; c+=near.min()<.5
        print(e['j'],'t %.1f touch %d'%(e['time'],e['touch']),'| own end %.2f partner end %.2f m'%tuple(near),'| own |a| %.2f turn %+.2f, partner |a| %.2f turn %+.2f cos %+.2f'%(np.hypot(*m(w)),m(z[:,5]),np.hypot(*m(p)),m(z[:,8]),cs),'| F',a[-12:,9][::3].tolist(),'end: along %.0f across %.0f N, M %.1f, yawrate %.2f'%tuple(a[-1,10:14]))
    print('detaches with an end within 0.5 m of an obstacle/wall:',c,'of',n)
