"""Exploratory diagnosis (key 1, existing checkpoints): scripted key presses through the real demo KeyboardDriver."""
import sys,json,math,os,time,itertools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
R='/tmp2/b13902044/rpl/who-leads/'
_S={}
def init():
    import torch; torch.set_num_threads(1)
    from who_leads.rolecarry.bank import RouteCache
    _S['cache']=RouteCache()
def subj(name):
    if name not in _S:
        from who_leads.rolecarry.agents import RouteAgent
        from who_leads.rolecarry.policy import RoleCarryAgent
        _S[name]=RouteAgent(cache=_S['cache']) if name.startswith(('mirror','follow','guard')) else RoleCarryAgent.load(R+f'results/rolecarry/checkpoints/{name}/final.pt',deterministic=True)
    return _S[name]
def w2a(view,v):
    x=np.asarray(view.bar_mat[:2,0],float); x=x/max(np.hypot(*x),1e-9); y=np.array((-x[1],x[0]))
    return np.array((v@x,v@y,0.0))
def job(j):
    from who_leads.envs.tidycarry import Params,TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.demo3d import KeyboardDriver,KeyInput
    name,task,i,seat,ev,acc,on,per=j[:8]; crel=j[8] if len(j)>8 else .9; b=0.
    p=Params(); scene=test_scenes(task,16,key=1)[i]; routes=_S['cache'].get(scene)
    env=TidyCarryEnv(task,p); env.reset(scene=scene); raw=env.raw_state()
    s=subj(name); s.reset(scene)
    kb=KeyboardDriver(p,accel=(acc if acc<9 else 1000.0),c_released=crel); kb.reset()
    t0=None; t=0.; d=None; F=[]; lat=[]; rh=[]; base=None; out=None; vs=None; hist=[]; tcmd=[]
    lag=int(round(float(name[6:] or 0)/p.decision_dt)) if name.startswith('mirror') else 0
    den=max(routes.start_cost,1e-6)
    while True:
        sv,pv=robot_view(raw,seat),robot_view(raw,1-seat)
        bar=np.asarray(raw['bar_pos'][:2],float); bv=np.asarray(sv.bar_lin_vel[:2],float)
        if t0 is None and 1-float(routes.value(bar,0))/den>=.4 and np.hypot(*bv)>.3 and routes.clearance(bar)>.6:
            t0=t; u=bv/np.hypot(*bv); base=bar.copy(); vs=float(np.hypot(*bv)); sg=1. if (i+seat)%2 else -1.
            d={'rev':-u,'side':sg*np.array((-u[1],u[0]))}.get(ev)
            if d is None: d=sg*np.array((-u[1],u[0]))
        k=KeyInput()
        if t0 is not None:
            e=t-t0
            if ev=='brake': k=KeyInput(brake=True)
            elif ev in('fwdlat','fwdstop'): k=KeyInput(dx=u[0],dy=u[1])
            elif ev in('rev','side'): k=KeyInput(dx=d[0],dy=d[1])
            elif ev=='tap' and (e%per)<on-1e-9: k=KeyInput(dx=d[0],dy=d[1])
        ap=kb.act(pv,k)
        a=np.asarray(s.act(sv),float)
        if t0 is not None and name.startswith('mirror'):
            x=np.asarray(pv.bar_mat[:2,0],float);y=np.array((-x[1],x[0])); tcmd.append(ap[0]*x+ap[1]*y)
            if len(tcmd)>lag: a=w2a(sv,tcmd[-1-lag])
            else: a=w2a(sv,hist[-1])
        if t0 is not None and name.startswith(('follow','guard')):
            v=np.asarray(sv.bar_lin_vel[:2],float)/p.max_speed; w=np.asarray(sv.wrench[:2],float)
            if name.startswith('follow'):
                f=-w; n=np.hypot(*f); a=w2a(sv,v+(f/n*(n-1)/150 if n>1 else 0))
            else:
                g=d if ev=='fwdlat' else -u; Fd=float(name[5:]); b=float(np.clip(b+.01*(Fd-w@g)/5,-1,1)); f=-w+(w@g)*g; a=w2a(sv,v+f/150+b*g)
        x=np.asarray(sv.bar_mat[:2,0],float);y=np.array((-x[1],x[0])); hist.append(a[0]*x+a[1]*y) if (t0 is None or not name.startswith('mirror')) else None
        A=np.zeros((2,3));A[seat]=a;A[1-seat]=ap
        _,_,term,tr,info=env.step(A); raw=env.raw_state(); t+=p.decision_dt
        if t0 is not None:
            F.append(float(np.max(info['peak_wrench_norm'][:,0]))); lat.append(float((np.asarray(raw['bar_pos'][:2])-base)@d))
            if name.startswith('P3S'): rh.append(float(s.role()[0]))
        if term or tr: out=info['outcome']; break
        if t0 is not None and t-t0>=(6. if ev in('tap','none') else 3.5): break
        if t>30: break
    return dict(name=name,task=task,i=i,seat=seat,ev=ev,acc=acc,on=on,per=per,t0=t0,v0=vs,out=out,dt=None if t0 is None else round(t-t0,2),Fmax=max(F) if F else None,F0=F[0] if F else None,lat=lat[-1] if lat else None,v1=float(np.hypot(*np.asarray(raw['bar_vel'][:2]))),vlat=((lat[-1]-lat[-26])/1.0 if len(lat)>26 else None),rh=float(np.mean(rh[-50:])) if rh else None,rh0=rh[0] if rh else None)
if __name__=='__main__':
    which=sys.argv[1]; out=sys.argv[2]
    sc=[(t,i,s) for t in('T1','T4','T8') for i in range(int(sys.argv[3])) for s in(0,1)]
    P=['P3S_s72','P3S_s73','P3S_s78','P3S_s79']
    if which=='sudden': J=[(n,*c,ev,a,0,0) for n in P for c in sc for ev in('rev','side','brake') for a in(.25,.5,9)]
    if which=='mirror': J=[(n,*c,ev,a,0,0) for n in('mirror0','mirror0.12','mirror0.24') for c in sc for ev in('rev','brake') for a in(.25,.5)]
    if which=='tap': J=[(n,*c,'tap',a,on,per) for n in P[::2] for c in sc for a in(.25,.5) for on,per in((.12,.4),(.2,.6),(.4,1.),(.8,1.5),(6.,6.))]+[(n,*c,'none',.25,0,1) for n in P[::2] for c in sc]
    if which=='cliff': J=[(n,*c,ev,a,0,0,.9) for n in P[::2] for c in sc for ev in('rev','brake') for a in(.3,.35,.4)]
    if which=='crel': J=[(n,*c,'rev',a,0,0,cr) for n in P[::2] for c in sc for a in(.35,.5) for cr in(.95,1.0)]
    if which=='ideal': J=[('follow',*c,'tap',a,on,per) for c in sc for a in(.25,.5) for on,per in((.12,.4),(.2,.6),(.4,1.),(.8,1.5),(6.,6.))]+[('follow',*c,'none',.25,0,1) for c in sc]+[('guard%d'%F,*c,ev,.25,0,0) for c in sc for F in(6,10,14) for ev in('fwdlat','fwdstop')]
    t=time.time()
    with ProcessPoolExecutor(int(sys.argv[4]),mp_context=mp.get_context('spawn'),initializer=init) as ex: L=list(ex.map(job,J,chunksize=4))
    json.dump(L,open(out,'w')); print(which,len(L),round(time.time()-t),'s')
