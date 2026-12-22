import sys,json,time,collections,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
R='/tmp2/b13902044/rpl/who-leads/results/rolecarry/diag/'; sys.path[:0]=[R+'Z_demo_suite',R+'V3_scorecard']
import suite
LOG=[]
def init():
    suite._init()
    from who_leads.envs.tidycarry.env import TidyCarryEnv as T
    o=T._track_contacts
    def f(self):
        r=o(self); LOG.extend((round(self.time,2),x) for x in r); return r
    T._track_contacts=f
def job(j):
    n,row,t,i,s=j; k=('T1','T4','T8').index(t); LOG.clear()
    o=suite._job(dict(name=n,spec='comply' if n=='comply' else f'results/rolecarry/checkpoints/{n}/final.pt',row=row,task=t,i=i,seat=s,key=1,pool=16,rng_seed=7+1000*k+i))
    who=lambda x:'own' if f'robot{s}' in x and f'robot{1-s}' not in x else 'partner' if f'robot{1-s}' in x and f'robot{s}' not in x else 'bar' if 'bar' in x else 'both'
    c=[x for x in LOG if x[1].startswith(('touch','collision'))]; fatal=[x for x in LOG if x[1].startswith('collision')]
    return n,row,o['outcome'],who(c[0][1]) if c else None,who(fatal[-1][1]) if fatal and o['outcome']=='collision' else None
if __name__=='__main__':
    J=[(n,r,t,i,s) for r,m in(('obstacle_seeker',8),('random_walk',4)) for n in('P3S_s72','P3S_s78','comply') for t in('T1','T4','T8') for i in range(m) for s in(0,1)]
    t=time.time()
    with ProcessPoolExecutor(11,mp_context=mp.get_context('spawn'),initializer=init) as ex: L=list(ex.map(job,J))
    print(len(L),round(time.time()-t),'s')
    for r in('obstacle_seeker','random_walk'):
        for g in('P3S','comply'):
            X=[x for x in L if x[1]==r and x[0].startswith(g)]; print(r,g,len(X),dict(collections.Counter(x[2] for x in X)),'first contact',dict(collections.Counter(x[3] for x in X)),'fatal collision by',dict(collections.Counter(x[4] for x in X if x[4])))
