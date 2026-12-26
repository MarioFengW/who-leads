"""Per-arm behavior cloning with action chunking (small MLP).
Observation modes (built from the stored 'force+partner' vector):
  blind   = own joints/eef/gripper + pot pose + own handle
  force   = blind + own wrist force/torque
  partner = blind + partner eef position (MIMIC-D style)
Optional 'side' input = a pre-agreed route convention (+1/-1)."""
import os, sys, numpy as np, torch, torch.nn as nn
H = 10          # predicted chunk length
DB = None       # blind dim, set from data (total - 9)

def select(obs, mode):
    db = obs.shape[-1] - 9
    if mode == "blind": return obs[..., :db]
    if mode == "force": return obs[..., :db + 6]
    if mode == "partner": return np.concatenate([obs[..., :db], obs[..., -3:]], -1)
    raise ValueError(mode)

class Policy(nn.Module):
    def __init__(self, din, hid=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, H * 7))
        self.register_buffer("mu", torch.zeros(din)); self.register_buffer("sd", torch.ones(din))
    def forward(self, x):
        return self.net((x - self.mu) / self.sd).view(-1, H, 7)

def build_dataset(eps, arm, mode, use_side):
    X, Y = [], []
    for e in eps:
        o = select(e[f"obs{arm}"], mode); a = e[f"act{arm}"]; T = len(a)
        if use_side: o = np.concatenate([o, np.full((T, 1), e["side"], np.float32)], 1)
        idx = np.minimum(np.arange(T)[:, None] + np.arange(H)[None], T - 1)
        X.append(o); Y.append(a[idx])
    return np.concatenate(X), np.concatenate(Y)

def train(eps, arm, mode, use_side, epochs=60, seed=0):
    torch.manual_seed(seed)
    X, Y = build_dataset(eps, arm, mode, use_side)
    pol = Policy(X.shape[1])
    pol.mu[:] = torch.tensor(X.mean(0)); pol.sd[:] = torch.tensor(X.std(0) + 1e-3)
    X = torch.tensor(X); Y = torch.tensor(Y)
    opt = torch.optim.AdamW(pol.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for k in range(0, len(X), 512):
            b = perm[k:k + 512]
            loss = ((pol(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return pol, float(loss)

if __name__ == "__main__":
    eps = list(np.load(sys.argv[1], allow_pickle=True)); outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    configs = [("blind", False), ("blind", True), ("force", True), ("partner", True), ("force", False)]
    for mode, side in configs:
        for arm in (0, 1):
            pol, l = train(eps, arm, mode, side)
            name = f"{mode}{'_side' if side else ''}_arm{arm}.pt"
            torch.save(pol, os.path.join(outdir, name)); print(name, "final loss", round(l, 4), flush=True)
