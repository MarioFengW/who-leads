"""Validate traces and report only paired denominators. Run from the PC."""
import csv
from pathlib import Path
import json
import sys
from gates import MODES
from report import read

ROOT = Path.home() / 'rf_logs/oracle-lb-v1'
OUTPUT = Path.home()/"coop-lift/logs/oracle-lb-v1"
CONDS = ('normal','late','slow','reverse')
SEEDS = range(1000,1010)


def check(path, cond, mode):
    rows = read(path)
    lines = path.read_text().splitlines()
    draws = [l for l in lines if l.startswith('RNG ')]
    if len(draws) != len(rows)//3 - int(cond in ('late','reverse')):
        raise ValueError(f'Unexpected policy call count in {path}')
    gates = [json.loads(l[5:]) for l in lines if l.startswith('GATE ')]
    waits = json.loads(path.with_suffix('.waits').read_text()[6:])
    if sum(waits.values()) != len(gates) or len({g['sub'] for g in gates})!=len(gates):
        raise ValueError(f'Inconsistent waits in {path}')
    for g in gates:
        t = g['sub']-1
        for i,mask in enumerate(g['mask']):
            if mask in ('open','freeze') and rows[t]['arms'][i]['cmd'] != g['previous'][i]:
                raise ValueError(f'Hold failed in {path}')
    if mode == 'base' and gates:
        raise ValueError('vanilla modified')
    return rows, draws, gates, waits


def collect(root):
    records = {}
    for s in SEEDS:
        for cond in CONDS:
            name=f'{s}_{cond}.log'
            if not (root/'base'/name).exists():
                continue
            for mode in MODES:
                path=root/mode/name
                if not path.exists():
                    continue
                rows,draws,gates,waits=check(path,cond,mode)
                if mode=='base':
                    ref,noise=rows,draws
                else:
                    n=min(len(noise),len(draws))
                    if draws[:n]!=noise[:n]:
                        raise ValueError(f'RNG mismatch {path}')
                    before=gates[0]['sub']-1 if gates else len(ref)
                    if rows[:before]!=ref[:before] or (not gates and len(rows)!=len(ref)):
                        raise ValueError(f'Divergence before first gate {path}')
                records[s,cond,mode] = dict(scene=s,condition=cond,mode=mode,
                    ok=int(rows[-1]['success']), steps=len(rows),
                    brief_only=int(not rows[-1]['success'] and any(r['success'] for r in rows)),
                    peak_mm=round(1000*max(r['xyz'][2] for r in rows),1),
                    decision_peak_mm=round(1000*max(r['xyz'][2] for r in rows[5::6]),1),
                    **waits)
    return records


def table(records):
    def ok(s,c,m='base'):
        return records[s,c,m]['ok']
    print('# Lift Barrier timing screen\n')
    print(f'{len(records)}/200 validated rollouts including vanilla. Each row uses only matched scenes.\n')
    print('|Condition|Method|Vanilla|Method success|Wins|Losses|Recovered / lost to delay|Gate fired|')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for c in CONDS:
        for m in MODES[1:]:
            ids=[s for s in SEEDS if (s,c,m) in records and (s,'normal','base') in records]
            if not ids:
                continue
            delta=[ok(s,c,m)-ok(s,c) for s in ids]
            risk=[s for s in ids if ok(s,'normal') and not ok(s,c)]
            fired=sum(any(records[s,c,m][k] for k in ('grasp','lift','fixed')) for s in ids)
            n=len(ids)
            recovered=f'{sum(ok(s,c,m) for s in risk)}/{len(risk)}' if risk else '—'
            print(f'|{c}|{m}|{sum(ok(s,c) for s in ids)}/{n}|{sum(ok(s,c,m) for s in ids)}/{n}|'
                  f'{delta.count(1)}|{delta.count(-1)}|{recovered}|{fired}/{n}|')
    print('\n## Recoveries and normal retention on the same scene')
    for m in MODES[1:]:
        for c in CONDS[1:]:
            ids=[s for s in SEEDS if (s,c,m) in records and (s,'normal',m) in records]
            if not ids:
                continue
            risk=[s for s in ids if ok(s,'normal') and not ok(s,c)]
            rescued=[s for s in risk if ok(s,c,m) and ok(s,'normal',m)]
            lost=[s for s in ids if ok(s,'normal') and not ok(s,'normal',m)]
            print(f'\n- {m} / {c} recovered and retained {len(rescued)}/{len(risk)} {rescued}. Normal losses {lost}.')


if __name__=='__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    records=collect(ROOT)
    if records:
        with (OUTPUT/'scenes.tmp').open('w') as f:
            out=csv.DictWriter(f,fieldnames=list(next(iter(records.values()))))
            out.writeheader()
            out.writerows(records.values())
        (OUTPUT/'scenes.tmp').replace(OUTPUT/'scenes.csv')
    table(records)
