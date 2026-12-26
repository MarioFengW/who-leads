"""Behavior cloning on partner-pool demos, optionally with a short observation history.
History = current obs plus obs from 2, 4, 6, 8 steps ago (0.4 s at 20 Hz), so the arm can
see how the pot (and through it, the partner) has been moving."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bc import Policy, select, H, train as _unused
LAGS = (0, 2, 4, 6, 8)

def stack_history(o, lags):
    T = len(o); idx = np.arange(T)
    return np.concatenate([o[np.maximum(idx - l, 0)] for l in lags], 1)

def build(eps, arm, mode, hist):
    X, Y = [], []
    for e in eps:
        if e["arm"] != arm: continue
        o = select(e["obs"], mode); a = e["act"]; T = len(a)
        if hist: o = stack_history(o, LAGS)
        idx = np.minimum(np.arange(T)[:, None] + np.arange(H)[None], T - 1)
        X.append(o); Y.append(a[idx])
    return np.concatenate(X), np.concatenate(Y)

def train(eps, arm, mode, hist, epochs=60, seed=0):
    torch.manual_seed(seed)
    X, Y = build(eps, arm, mode, hist)
    pol = Policy(X.shape[1])
    pol.mu[:] = torch.tensor(X.mean(0)); pol.sd[:] = torch.tensor(X.std(0) + 1e-3)
    X = torch.tensor(X); Y = torch.tensor(Y)
    opt = torch.optim.AdamW(pol.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for k in range(0, len(X), 512):
            b = perm[k:k + 512]; loss = ((pol(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return pol, loss.item()

def job(args):
    path, outdir, mode, hist, arm = args
    torch.set_num_threads(1)
    eps = sum([list(np.load(p_, allow_pickle=True)) for p_ in path.split(',')], [])
    pol, l = train(eps, arm, mode, hist, seed=int(os.environ.get("SEED", 0)))
    name = os.environ.get("NAME", "pool") + f"_{mode}{'_hist' if hist else ''}_arm{arm}.pt"
    torch.save(pol.state_dict() | {"_din": torch.tensor(pol.mu.shape[0])}, os.path.join(outdir, name))
    return name, round(l, 5)

if __name__ == "__main__":
    from multiprocessing import Pool
    path, outdir = sys.argv[1], sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    modes = os.environ.get("MODES", "blind,force").split(","); hists = [h == "1" for h in os.environ.get("HISTS", "0,1").split(",")]
    jobs = [(path, outdir, m, h, a) for m in modes for h in hists for a in (0, 1)]
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for name, l in p.imap_unordered(job, jobs): print(name, "loss", l, flush=True)
