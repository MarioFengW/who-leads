import json,math,collections,numpy as np
P='results/rolecarry/diag/'
def rd(p): return [json.loads(l) for l in open(P+p)]
def load(fs):
    seen={}
    for f in fs:
        for e in rd(f): seen.setdefault((e['name'],e['row'],e['task'],e['i'],e['seat']),e)
    return list(seen.values())
V=load(['V3_scorecard/cal2_part1.jsonl','V3_scorecard/cal2_part2.jsonl','P3_screen/ctrl_v3_key1.jsonl','P3_screen/p3_v3_key1.jsonl','P4_screen/p4_v3_key1.jsonl'])
D=load(['Z_demo_suite/part1.jsonl','Z_demo_suite/part2.jsonl','P3_screen/p3_demo_key1.jsonl','P4_screen/p4_demo_key1.jsonl'])
def arm(n): return n.rsplit('_s',1)[0] if '_s' in n and n.split('_s')[-1].isdigit() else n
G={'comply':['comply'],'geo':['geo']}
for e in V: 
    a=arm(e['name']); G.setdefault(a,[]); 
    if e['name'] not in G[a]: G[a].append(e['name'])
sc=lambda e:float(e['success'])
fo=lambda e:float(all(e['sides'][int(j)]==v for j,v in e['forced'].items()))
idx=collections.defaultdict(dict)
for e in V: idx[(e['name'],e['row'])][(e['task'],e['i'],e['seat'])]=e
rng=np.random.default_rng(0)
def mats(a,row,f):
    ks=sorted({(k[0],k[1]) for n in G[a] for k in idx[(n,row)]})
    M=np.array([[np.mean([f(idx[(n,row)][(t,i,s)]) for s in(0,1)]) for t,i in ks] for n in G[a]])
    return ks,M
def boot(a,b,B=4000,seeds=True):
    parts=[('follower',sc),('leader>follower',sc),('detour_strong',fo)]
    MA=[mats(a,*p) for p in parts]; MB=[mats(b,*p) for p in parts]
    out=[]
    for _ in range(B):
        r=[]
        sa=rng.integers(0,len(G[a]),len(G[a])) if seeds else np.arange(len(G[a])); sb=rng.integers(0,len(G[b]),len(G[b])) if seeds else np.arange(len(G[b]))
        va=[];vb=[]
        for (ks,A),(ks2,Bm) in zip(MA,MB):
            c=[]
            for t in('T1','T4','T8'):
                w=[i for i,k in enumerate(ks) if k[0]==t]; c+=list(rng.choice(w,len(w)))
            va.append(A[sa][:,c].mean(1)); vb.append(Bm[sb][:,c].mean(1))
        A3=lambda v:np.minimum((v[0]+v[1])/2,v[2]).mean()
        out.append([A3(va),A3(vb),A3(va)-A3(vb),va[0].mean()-vb[0].mean(),va[2].mean()-vb[2].mean()])
    return np.percentile(out,[2.5,50,97.5],0),np.mean(np.array(out)>0,0)
print('A_v3 bootstrap over scenes (stratified by task) x seeds: arm, 95% CI')
for a in ['P3S','S2GB','P4M','P4MD','P4MG','P3D','P3O','P3F']:
    q,p=boot(a,'S2IB'); print(a,'A',np.round(q[:,0],3),'S2IB',np.round(q[:,1],3),'diff A',np.round(q[:,2],3),'P>0 %.2f'%p[2],'diff LEAD',np.round(q[:,3],3))
print('\nper-scene variability: P3S follower, mean over 4 seeds x 2 seats')
ks,M=mats('P3S','follower',sc); m=M.mean(0); print({k:round(x,2) for k,x in zip(ks,m) if x<.6})
print('scenes at 0-0.25:',(m<=.25).sum(),'0.25-0.75',((m>.25)&(m<.75)).sum(),'>=.75',(m>=.75).sum())
print('\nTAKE decomposition (share of episodes): ended before the switch / after: success, detach, collision, timeout')
for a in ['role_oracle','S2IB','P3S','S2GB']:
    E=[e for n in G[a] for e in idx[(n,'leader>follower')].values()]; n=len(E)
    pre=[e for e in E if e.get('t_sw1') is None]; po=[e for e in E if e.get('t_sw1') is not None]
    c=collections.Counter(e['outcome'] for e in po); print(a,'pre',round(len(pre)/n,2),collections.Counter(e['outcome'] for e in pre),'| after',{k:round(v/len(po),2) for k,v in c.items()})
print('\nF>L>F stage: died before sw1 / between / after sw2 -> success given sw2')
for a in ['comply','geo','stubborn','role_oracle','S2B','S2IB','P3S','S2GB','P4MD']:
  for row in('F>L>F','L>F>L'):
    E=[e for n in G[a] for e in idx[(n,row)].values()]; n=len(E)
    s0=[e for e in E if e.get('t_sw1') is None]; s1=[e for e in E if e.get('t_sw1') is not None and e.get('t_sw2') is None]; s2=[e for e in E if e.get('t_sw2') is not None]
    f=lambda X:dict((k,round(v/n,2)) for k,v in collections.Counter(e['outcome'] for e in X).items())
    print(f'{a:12s}{row} pre-sw1',f(s0),'| mid',f(s1),'| after sw2 (%.2f)'%(len(s2)/n),f(s2),'succ|sw2 %.2f'%(np.mean([e['success'] for e in s2]) if s2 else float('nan')))
print('\nJoint per-situation adaptivity: same scene+seat, leads passive AND follows detour (overlap scenes only)')
for a in ['comply','geo','stubborn','role_oracle','B640x4','S2P','S2B','S2I','S2IB','P3S','S2GB','P4M','P4MD']:
    L=[];F=[];J=[]
    for n in G[a]:
        x,y=idx[(n,'follower')],idx[(n,'detour_strong')]
        for k in set(x)&set(y): l,f=sc(x[k]),fo(y[k])*float(y[k]['outcome'] not in('detach','drop')); L.append(l);F.append(f);J.append(l*f)
    print(f'{a:12s} n {len(J)} lead {np.mean(L):.2f} follow&kept {np.mean(F):.2f} both {np.mean(J):.2f}')
print('\nfollowed vs followed&kept vs followed&success; per n_dec')
for a in ['comply','role_oracle','S2IB','P3S','S2GB','P4M']:
    E=[e for n in G[a] for e in idx[(n,'detour_strong')].values()]
    print(a,'fol %.2f fol&kept %.2f fol&succ %.2f'%(np.mean([fo(e) for e in E]),np.mean([fo(e)*(e['outcome']!='detach') for e in E]),np.mean([fo(e)*sc(e) for e in E])),{nd:(sum(len(e['forced'])==nd for e in E),round(np.mean([fo(e) for e in E if len(e['forced'])==nd]),2)) for nd in sorted({len(e['forced']) for e in E})})
print('\nDEMO suite')
Di=collections.defaultdict(list)
for e in D: Di[(arm(e['name']),e['row'])].append(e)
for row in ['post_reverse','random_walk','obstacle_seeker','orienting_leader','v7_long_press','tap_fast','tap_slow']:
    for a in ['comply','geo','role_oracle','S2IB','S2GB','P3S','P4M','P4MD','P4MG']:
        E=Di[(a,row)]; n=len(E)
        if not n: continue
        c=collections.Counter(e['outcome'] for e in E); res=np.sum([e['res'] for e in E],0);cnt=np.sum([e['cnt'] for e in E],0)
        dis=sum(e['dis'] for e in E); fol=sum(e['fol'] for e in E)
        print(f"{row:17s}{a:12s} n{n} succ {c['success']/n:.2f} det {c['detach']/n:.2f} col {c['collision']/n:.2f} to {c['timeout']/n:.2f} med t {np.median([e['time'] for e in E]):.1f} | resist",' '.join(f'{x/y:.3f}' if y else '-' for x,y in zip(res,cnt)),f'| auth {fol/dis if dis else float("nan"):.2f} strain {np.mean([e["strain_n"] for e in E]):.1f}')
