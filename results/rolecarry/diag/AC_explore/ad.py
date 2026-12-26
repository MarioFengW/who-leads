import sys,json,math,time
import numpy as np, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
_S={}
CK='results/rolecarry/checkpoints/%s/final.pt'
def init():
    import torch; torch.set_num_threads(1)
    from who_leads.rolecarry.bank import RouteCache
    _S['cache']=RouteCache()
def subj(n):
    if n not in _S:
        from who_leads.rolecarry.agents import ComplianceAgent
        from who_leads.rolecarry.policy import RoleCarryAgent
        _S[n]=ComplianceAgent() if n.startswith(('comply','side')) else RoleCarryAgent.load(CK%n,deterministic=True)
    return _S[n]
def W(view,a):
    x=np.asarray(view.bar_mat[:2,0],float); x=x/np.hypot(*x); y=np.array((-x[1],x[0])); return a[0]*x+a[1]*y
def w2a(view,v):
    x=np.asarray(view.bar_mat[:2,0],float); x=x/np.hypot(*x); y=np.array((-x[1],x[0])); return np.array((v@x,v@y,0.))
def cycle(j):
    from who_leads.envs.tidycarry import Params,TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.demo3d import KeyboardDriver,KeyInput
    _,name,task,i,seat=j; p=Params(); sc=test_scenes(task,16,key=1)[i]; ro=_S['cache'].get(sc)
    env=TidyCarryEnv(task,p); env.reset(scene=sc); raw=env.raw_state(); s=subj(name); s.reset(sc); kb=KeyboardDriver(p); kb.reset()
    t=0.;t0=None;L=[];cyc=0;den=max(ro.start_cost,1e-6);out=None;res=[]
    while t<40 and cyc<2:
        sv,pv=robot_view(raw,seat),robot_view(raw,1-seat); bar=np.asarray(raw['bar_pos'][:2],float); g=np.asarray(ro.direction(bar,0),float)
        if t0 is None and ((1-float(ro.value(bar,0))/den>=.25 and np.hypot(*sv.bar_lin_vel[:2])>.25) or (cyc==1)) and float(np.hypot(*(bar-sc.goal)))>1.5:
            t0=t; n=np.array((-g[1],g[0])); d=n if ro.clearance(bar+1.2*n)>ro.clearance(bar-1.2*n) else -n; L=[]; v0=ro.value(bar,0)
        e=None if t0 is None else t-t0; on=e is not None and e<3.
        ap=kb.act(pv,KeyInput(dx=d[0],dy=d[1]) if on else KeyInput()); a=np.clip(np.asarray(s.act(sv),float),-1,1)
        A=np.zeros((2,3));A[seat]=a;A[1-seat]=ap; _,_,te,tr,info=env.step(A); raw=env.raw_state(); t+=p.decision_dt
        if e is not None:
            w=W(sv,a); bv=np.asarray(raw['bar_vel'][:2],float)/.5; L.append((e,w@d,w@g,bv@d,bv@g,float(np.max(info['peak_wrench_norm'][:,0])),float(ro.value(np.asarray(raw['bar_pos'][:2],float),0))))
        if te or tr: out=info['outcome']
        if out or (e is not None and e>=8.):
            if L:
                z=np.array(L); pr=z[z[:,0]<3]; re=z[z[:,0]>=3]
                def first(ok,ts,k=8):
                    c=np.convolve(ok.astype(int),np.ones(k,int),'valid') if len(ok)>=k else np.array([]); h=np.where(c==k)[0]; return float(ts[h[0]]) if len(h) else None
                res.append(dict(cyc=cyc,ty=first(pr[:,1]>.35,pr[:,0]),disp=float(pr[:,3].sum()*.02),tug=float(np.maximum(-pr[:,1],0).sum()*.04),tb=(first(re[:,2]>.35,re[:,0]-3.) if len(re) else None),prog=(float(re[0,6]-re[-1,6]) if len(re)>20 else None),F=float(z[:,5].max()),full=len(re)>120,out=out))
            if out: break
            cyc+=1; t0=None
    return dict(kind='cycle',name=name,task=task,i=i,seat=seat,res=res,out=out)
def push(j):
    from who_leads.envs.tidycarry import Params,TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.envs.tidycarry.scene import Scene,Shape
    from who_leads.rolecarry.demo3d import KeyboardDriver,KeyInput
    _,name,D,off,seat=j; p=Params(); wall=D==0
    sx=10.0 if wall else 3.5; gx=(5.5,8.) if wall else (11.5,5.)
    sc=Scene(task='T1',seed=None,arena=(14.,10.),walls=(),obstacles=((Shape('cylinder',(7.,1.5),radius=.4),) if wall else (Shape('cylinder',(sx+.8+.27+D+.6,5.+off),radius=.6),)),start_center=(sx,5.),start_yaw=0. if seat==1 else math.pi,goal=gx)
    env=TidyCarryEnv('T1',p); env.reset(scene=sc); raw=env.raw_state(); s=subj(name); s.reset(sc); kb=KeyboardDriver(p); kb.reset(); t=0.;b=0.;ev=[];out=None;F=0
    me=f'robot{seat}'; sgn=-1. if off>0 else 1.
    while t<9.:
        sv,pv=robot_view(raw,seat),robot_view(raw,1-seat); a=np.asarray(s.act(sv),float); rp=np.asarray(raw['robot_pose'],float)
        if name.startswith('side') and not wall:
            o=sc.obstacles[0].center; g=np.array((0.,sgn)); v=np.asarray(sv.bar_lin_vel[:2],float)/.5; w=np.asarray(sv.wrench[:2],float)
            if abs(rp[seat,1]-o[1])<1.05 and rp[seat,0]<o[0]+.9: b=float(np.clip(b+.002*(float(name[4:])-w@g),-1,1)); f=-w+(w@g)*g; a=w2a(sv,v+f/150+b*g)
        ap=kb.act(pv,KeyInput(dx=1.)); A=np.zeros((2,3));A[seat]=a;A[1-seat]=ap; _,_,te,tr,info=env.step(A); raw=env.raw_state(); t+=p.decision_dt; F=max(F,float(info['peak_wrench_norm'].max()))
        ev+=[(round(t,2),x.replace(me,'OWN').replace(f'robot{1-seat}','PARTNER')) for x in info['events'] if x.startswith(('touch','collision','detach'))]
        if te or tr: out=info['outcome']; break
    c=[x for x in ev if x[1].startswith(('touch','collision'))]
    fb=None if not c else ('own' if 'OWN' in c[0][1] else 'partner' if 'PARTNER' in c[0][1] else 'bar')
    return dict(kind='push',name=name,D=D,off=off,seat=seat,out=out,t=t,first=fb,ev=ev[:4],F=F,ownx=float(raw['robot_pose'][seat][0]),passed=bool(not wall and raw['robot_pose'][seat][0]>sx+.8+.27+D+1.2))
def run(j): return cycle(j) if j[0]=='c' else push(j)
if __name__=='__main__':
    A=dict(S2IB=['S2IB_s52','S2IB_s53','S2IB_s66','S2IB_s67'],P3S=['P3S_s72','P3S_s73','P3S_s78','P3S_s79'],S2GB=['S2GB_s60','S2GB_s61','S2GB_s64','S2GB_s65'],S2G=['S2G_s50','S2G_s51'],B640=['B640x4_s26','B640x4_s27'])
    if sys.argv[1]=='c': J=[('c',n,t,i,s) for a in A for n in A[a] for t in('T1','T4','T8') for i in(1,3,5) for s in(0,1)]
    else: J=[('p',n,D,o,s) for n in A['P3S']+A['S2IB']+A['B640']+['comply','side6','side10'] for D in(1.2,2.4) for o in(-.5,-.25,-.05,.05,.25,.5) for s in(0,1)]+[('p',n,0,o,s) for n in A['P3S']+['comply'] for o in(0,) for s in(0,1)]
    t=time.time()
    with ProcessPoolExecutor(int(sys.argv[3]),mp_context=mp.get_context('spawn'),initializer=init) as ex: L=list(ex.map(run,J,chunksize=3))
    json.dump(L,open(sys.argv[2],'w')); print(sys.argv[1],len(L),round(time.time()-t),'s')
