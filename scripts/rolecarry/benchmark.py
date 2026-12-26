"""Throughput of the rolecarry rollout (vec.py) and of one PPO update on CPU and GPU.

uv run --extra rolecarry python scripts/rolecarry/benchmark.py --workers 8 16 --envs-per-worker 16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from who_leads.rolecarry.bank import bank_name
from who_leads.rolecarry.features import FeatureConfig
from who_leads.rolecarry.policy import ACT_DIM, Actor, Critic
from who_leads.rolecarry.runner import g_dim
from who_leads.rolecarry.vec import VecCarry, WorkerConfig

REPO = Path(__file__).resolve().parents[2]


def rollout(workers: int, k: int, steps: int, tasks: list[str]) -> float:
    root = REPO / "cache" / "rolecarry" / "banks"
    banks = {t: str(root / bank_name(t, "eval", 0, 512)) for t in tasks}
    cfg = WorkerConfig(banks=banks, task_weights={t: 1.0 for t in tasks}, envs_per_worker=k, seed=0)
    vec = VecCarry(cfg, workers)
    actor = Actor(FeatureConfig().obs_dim, aux_dim=1)
    obs, _, _ = vec.reset()
    for _ in range(5):  # warm up
        obs, *_ = vec.step(np.zeros((vec.n, ACT_DIM)))
    t0 = time.time()
    for _ in range(steps):
        with torch.no_grad():
            a = actor.dist(torch.as_tensor(obs)).sample().numpy()
        obs, *_ = vec.step(a)
    dt = time.time() - t0
    vec.close()
    return vec.n * steps / dt


def update(device: str, n: int = 32768, epochs: int = 5, minibatches: int = 8) -> float:
    dev = torch.device(device)
    od = FeatureConfig().obs_dim
    actor, critic = Actor(od, aux_dim=1).to(dev), Critic(g_dim(od)).to(dev)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    obs, g = torch.randn(n, od, device=dev), torch.randn(n, g_dim(od), device=dev)
    act, ret = torch.randn(n, ACT_DIM, device=dev), torch.randn(n, device=dev)
    t0 = time.time()
    mb = n // minibatches
    for _ in range(epochs):
        for k in range(minibatches):
            i = slice(k * mb, (k + 1) * mb)
            loss = (
                -actor.dist(obs[i]).log_prob(act[i]).sum(-1).mean()
                + ((critic(g[i]) - ret[i]) ** 2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--workers", type=int, nargs="+", default=[8])
    p.add_argument("--envs-per-worker", type=int, default=16)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--tasks", nargs="+", default=["T1", "T4", "T8"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    print(f"update 32768 x 5 x 8 on cpu ({a.threads} threads): {update('cpu'):.2f} s", flush=True)
    if a.gpu and torch.cuda.is_available():
        update("cuda")
        print(f"update on cuda: {update('cuda'):.2f} s", flush=True)
    for w in a.workers:
        print(
            f"rollout {w} workers x {a.envs_per_worker} envs: "
            f"{rollout(w, a.envs_per_worker, a.steps, a.tasks):.0f} decisions/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
