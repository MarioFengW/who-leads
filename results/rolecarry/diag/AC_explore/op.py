import sys,math,time,json,collections,multiprocessing as mp
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import ad
def job(j):
    from who_leads.envs.tidycarry import Params,TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.demo3d import KeyboardDriver,KeyInput
    n,ang,on,t_,i,seat=j; p=Params(); sc=test_scenes(t_,16,key=1)[i]; ro=ad._S['cache'].get(sc); env=TidyCarryEnv(t_,p); env.reset(scene=sc); raw=env.raw_state(); s=ad.subj(n); s.reset(sc); kb=KeyboardDriver(p); kb.reset(); t=0.;d=None;out=None
    while t<on+3.:
        sv,pv=robot_view(raw,seat),robot_view(raw,1-seat)
        if d is None and t>=on-1e-6:
            g=np.asarray(ro.direction(np.asarray(raw['bar_pos'][:2],float),0),float); a=math.radians(ang*(1 if i%2 else -1)); d=np.array((math.cos(a)*g[0]-math.sin(a)*g[1],math.sin(a)*g[0]+math.cos(a)*g[1]))
        ap=kb.act(pv,KeyInput(dx=d[0],dy=d[1]) if d is not None else KeyInput()); A=np.zeros((2,3));A[seat]=np.asarray(s.act(sv),float);A[1-seat]=ap; _,_,te,tr,info=env.step(A); raw=env.raw_state(); t+=p.decision_dt
        if te or tr: out=info['outcome']; break
    return n,ang,on,out,round(t-on,2)
if __name__=='__main__':
    N=['P3S_s72','P3S_s73','P3S_s78','P3S_s79','S2IB_s52','S2IB_s66','S2GB_s60','S2GB_s65','comply']
    J=[(n,a,on,t,i,s) for n in N for a in(0,45,90,135,180) for on in(0.,1.) for t in('T1','T4','T8') for i in(1,4) for s in(0,1)]
    t=time.time()
    with ProcessPoolExecutor(11,mp_context=mp.get_context('spawn'),initializer=ad.init) as ex: L=list(ex.map(job,J,chunksize=6))
    print(len(L),round(time.time()-t),'s')
    for a in('P3S','S2IB','S2GB','comply'):
        for on in(0.,1.):
            print(a,'press at t=%.0f s |'%on,' '.join('%d deg: drop %.2f'%(g,np.mean([x[3]=='detach' for x in L if x[0].startswith(a) and x[1]==g and x[2]==on])) for g in(0,45,90,135,180)),'| n per cell',sum(x[0].startswith(a) and x[1]==0 and x[2]==on for x in L),'median drop time',np.median([x[4] for x in L if x[0].startswith(a) and x[2]==on and x[3]=='detach'] or [np.nan]))
