"""Bounded local CPU queue with live matched scoring. Safe to resume."""
from pathlib import Path
import fcntl
import os
import subprocess
import time
from collections import Counter
from score import ROOT, OUTPUT, MODES, SEEDS

HERE = Path(__file__).resolve().parent


def pilot_workers():
    def active(name):
        return subprocess.run(['tmux','has-session','-t','='+name], stderr=subprocess.DEVNULL).returncode == 0
    return 2*active('rpl-oracle-pilot') + active('rpl-oracle-controls')


def publish():
    temp = OUTPUT/'report.tmp'
    with temp.open('w') as f:
        subprocess.run(['python3','score.py'],check=True,stdout=f)
    temp.replace(OUTPUT/'report.md')


def main():
    os.chdir(HERE)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Interleave methods within a scene. Each next perturbation has a paired normal.
    jobs=[(str(s),c,m) for s in [1002]+[i for i in SEEDS if i!=1002]
          for c in ('normal','late','slow','reverse') for m in MODES]
    attempts=Counter()
    live={}
    last_count=-1
    while True:
        for job,proc in list(live.items()):
            if proc.poll() is not None:
                if proc.returncode:
                    print('trial error',job,proc.returncode,flush=True)
                del live[job]
        pilot=pilot_workers()
        pending=[j for j in jobs if not (ROOT/j[2]/f'{j[0]}_{j[1]}.log').exists()]
        if len(pending)!=last_count:
            publish()
            last_count=len(pending)
            print(time.ctime(),last_count,'remaining',flush=True)
        if not pending and not live and not pilot:
            break
        for job in pending:
            if len(live)+pilot>=3:
                break
            if job in live or attempts[job]>=2:
                continue
            if pilot and job[0]=='1002' and job[1] in ('normal','late') and job[2]!='both':
                continue
            if pilot and job==('1002','late','both'):
                continue
            available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines()
                               if l.startswith('MemAvailable:')))
            if available < 7*1024**2:
                break
            attempts[job]+=1
            live[job]=subprocess.Popen(['nice','-n','10','bash','trial.sh',*job])
        if not live and not pilot and pending and all(attempts[j]>=2 for j in pending):
            raise RuntimeError(f'Failed jobs: {pending}')
        time.sleep(15)
    publish()
    print(time.ctime(),'complete',flush=True)


if __name__=='__main__':
    main()
