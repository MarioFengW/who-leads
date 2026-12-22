import json,math,collections,numpy as np
P='results/rolecarry/diag/'
def rd(p): return [json.loads(l) for l in open(P+p)]
V=[]
seen=set()
for f in ['V3_scorecard/cal2_part1.jsonl','V3_scorecard/cal2_part2.jsonl','P3_screen/ctrl_v3_key1.jsonl','P3_screen/p3_v3_key1.jsonl','P4_screen/p4_v3_key1.jsonl']:
    for e in rd(f):
        k=(e['name'],e['row'],e['task'],e['i'],e['seat'])
        if k in seen: continue
        seen.add(k); V.append(e)
names=sorted({e['name'] for e in V}); print(names)
def arm(n): return n.rsplit('_s',1)[0] if '_s' in n and n.split('_s')[-1].isdigit() else n
A=collections.defaultdict(list)
for e in V: A[(arm(e['name']),e['row'])].append(e)
arms=['geo','comply','stubborn','role_oracle','B640x4','S2P','S2B','S2I','S2IB','S2GB','P3S','P4M','P4MD','P4MG']
def m(x): 
    x=[v for v in x if v is not None and not(isinstance(v,float) and math.isnan(v))]
    return np.mean(x) if x else float('nan')
print('\n== binding side of A_v3 per seed')
for n in names:
    d={r:[e for e in V if e['name']==n and e['row']==r] for r in('follower','leader>follower','detour_strong')}
    if not all(d.values()): continue
    L=m([e['success'] for e in d['follower']]);T=m([e['success'] for e in d['leader>follower']])
    F=m([all(e['sides'][int(j)]==v for j,v in e['forced'].items()) for e in d['detour_strong']])
    print(f'{n:12s} LEAD {L:.2f} TAKE {T:.2f} side {(L+T)/2:.3f} FOLL {F:.3f} binding', 'LEAD' if (L+T)/2<F else 'FOLLOW')
print('\n== outcomes by row')
for r in ['follower','leader>follower','detour_strong','detour_weak','detour_tap','follower>leader','F>L>F','L>F>L','sudden_stop']:
    print('--',r)
    for a in arms:
        E=A.get((a,r)); 
        if not E: continue
        c=collections.Counter(e['outcome'] for e in E); n=len(E)
        lat=[e['latency'] for e in E if e.get('t_sw1') is not None]; ok=[x for x in lat if not math.isnan(x)]
        res=np.sum([e['res'] for e in E],0); cnt=np.sum([e['cnt'] for e in E],0)
        rs=' '.join(f'{x/c_:.3f}' if c_ else '  -  ' for x,c_ in zip(res,cnt))
        dis=sum(e['dis'] for e in E); fol=sum(e['fol'] for e in E)
        print(f"{a:12s} n{n:4d} succ {c['success']/n:.2f} det {(c['detach']+c['drop'])/n:.2f} col {c['collision']/n:.2f} to {c['timeout']/n:.2f} | lat med {np.median(ok) if ok else float('nan'):.2f} p90 {np.percentile(ok,90) if ok else float('nan'):.1f} found {len(ok)/max(len(lat),1):.2f} | resist 0-1/1-3/3-6/6+ {rs} | auth {fol/dis if dis else float('nan'):.2f} | tsucc {m([e['time'] for e in E if e['success']]):.1f}")
