"""Exploratory (key 1): a player that holds ONE key direction for the whole game, from t = 3 s."""
import sys,math,time,json,collections,multiprocessing as mp
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ad
def job(j):
    from who_leads.envs.tidycarry import Params,TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.demo3d import KeyboardDriver,KeyInput
    n,ang,tk,i,seat=j; p=Params(); sc=test_scenes(tk,16,key=1)[i]; ro=ad._S['cache'].get(sc); env=TidyCarryEnv(tk,p); env.reset(scene=sc); raw=env.raw_state(); s=ad.subj(n); s.reset(sc); kb=KeyboardDriver(p); kb.reset(); t=0.;d=None;out=None;L=[];first=None
    while out is None:
        sv,pv=robot_view(raw,seat),robot_view(raw,1-seat); bar=np.asarray(raw['bar_pos'][:2],float)
        if d is None and t>=3.:
            g=np.asarray(sc.goal)-bar; g/=np.hypot(*g); a=math.radians(ang*(1 if (i+seat)%2 else -1)); d=np.array((math.cos(a)*g[0]-math.sin(a)*g[1],math.sin(a)*g[0]+math.cos(a)*g[1])); b0=bar.copy(); t0=t; q=g-(g@d)*d; q=q/np.hypot(*q) if np.hypot(*q)>1e-3 else np.array((-d[1],d[0]))
        ap=kb.act(pv,KeyInput(dx=d[0],dy=d[1]) if d is not None else KeyInput()); a_=np.clip(np.asarray(s.act(sv),float),-1,1); A=np.zeros((2,3));A[seat]=a_;A[1-seat]=ap; _,_,te,tr,info=env.step(A); raw=env.raw_state(); t+=p.decision_dt
        if d is not None: w=ad.W(sv,a_); L.append((t-t0,w@d,w@q,(bar-b0)@d,(bar-b0)@q,float(np.max(info['peak_wrench_norm'][:,0]))))
        for x in info['events']:
            if first is None and x.startswith(('touch','collision')): first='own' if f'robot{seat}' in x else 'partner' if f'robot{1-seat}' in x else 'bar'
        if te or tr: out=info['outcome']
    z=np.array(L) if L else np.zeros((1,6)); la=z[z[:,0]>3]
    return dict(n=n,ang=ang,task=tk,i=i,seat=seat,out=out,t=round(t,1),first=first,resist=float(np.maximum(-la[:,1],0).mean()) if len(la) else None,along=float(la[:,1].mean()) if len(la) else None,toward=float(z[-1,4]),travel=float(z[-1,3]),F=float(z[:,5].max()))
if __name__=='__main__':
    J=[(n,a,t,i,s) for n in('P3S_s72','P3S_s78','comply') for a in(0,45,90,135,180) for t in('T1','T4','T8') for i in(1,4) for s in(0,1)]; t=time.time()
    with ProcessPoolExecutor(11,mp_context=mp.get_context('spawn'),initializer=ad.init) as ex: L=list(ex.map(job,J,chunksize=2))
    json.dump(L,open(Path(__file__).with_name('hold.json'),'w')); print(len(L),round(time.time()-t),'s')
    for g in('P3S','comply'):
        for a in(0,45,90,135,180):
            X=[e for e in L if e['n'].startswith(g) and e['ang']==a]; m=lambda k:np.mean([e[k] for e in X if e[k] is not None])
            print(g,a,'deg n',len(X),dict(collections.Counter(e['out'] for e in X)),'first contact',dict(collections.Counter(e['first'] for e in X)),'| end t med %.0f s | after 3 s: resist %.3f, own push along key %.2f | travel along key %.1f m, sideways toward goal %.2f m'%(np.median([e['t'] for e in X]),m('resist'),m('along'),m('travel'),m('toward')))
