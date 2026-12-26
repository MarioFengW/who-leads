"""Offline checks of a fitted guide on its validation episodes, before any simulator rollout.

For random validation windows it draws K samples from the frozen ego DP on the recorded observation and reports:
  forecast: partner-forecast MSE against a constant-mean forecast (standardized units, R^2)
  local: whether the true partner chunk prefers the true ego chunk over the same ego chunk shifted in time
  candidates: spread of the K samples and, per selection mode, the standardized distance of the chosen
              sample to the demonstrated ego chunk (lower = closer to what the demonstrator did)
Run from the RoboFactory robofactory directory (checkpoints are loaded relative to it).
"""
import argparse
import sys
from pathlib import Path

import dill
import hydra
import numpy as np
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import Guide, resize, H, HISTORY  # noqa: E402


def load_dp(path, device):
    payload = torch.load(open(path, "rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir=None)
    ws.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = ws.ema_model if cfg.training.use_ema else ws.model
    return policy.to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("guide", type=Path)
    p.add_argument("dp", help="ego DP checkpoint path, relative to the robofactory directory")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    ck = torch.load(a.guide, map_location="cpu", weights_only=True)
    g = Guide()
    g.load_state_dict(ck["state"])
    g.to(a.device).eval()
    ego_arm = ck["ego"]
    stores = [zarr.open(s, "r") for s in ck["stores"]]
    own, other = stores[ego_arm], stores[1 - ego_arm]
    ends = own["meta/episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    val = ck["validation_episodes"]
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dp = load_dp(a.dp, a.device)
    acts = [own["data/action"], other["data/action"]]
    sel = {m: [] for m in ("first", "mean", "guided", "true_partner", "oracle", "random_avg")}
    pick_same = {m: [] for m in ("mean", "guided")}
    agree, margin = [], []
    spread, f_mse, m_mse, local = [], [], [], []
    shifts = [-3, -2, -1, 1, 2, 3]
    for _ in range(a.n):
        e = int(rng.choice(val))
        t = int(rng.integers(starts[e] + HISTORY + 3, ends[e] - H - 3 + 1))
        hist = np.arange(t - HISTORY + 1, t + 1)
        cam = torch.from_numpy(own["data/head_camera"][hist[0]:hist[-1] + 1]).float().div(255)  # 3,3,240,320
        obs = dict(head_cam=cam[None].to(a.device),
                   agent_pos=torch.from_numpy(own["data/state"][hist[0]:hist[-1] + 1])[None].float().to(a.device))
        with torch.no_grad():
            out = dp.predict_action({k: v.repeat_interleave(a.k, 0) for k, v in obs.items()})["action"]
            cand = (out - g.mean[0]) / g.scale[0]                             # K,H,D
            ego_true = (torch.from_numpy(acts[0][t:t + H]).to(a.device) - g.mean[0]) / g.scale[0]
            par_true = (torch.from_numpy(acts[1][t:t + H]).to(a.device) - g.mean[1]) / g.scale[1]
            # guide input: 3 frames ending at t, previous commands ending at t-1
            images = resize(cam).unsqueeze(0).to(a.device)
            state = torch.from_numpy(acts[0][hist - 1])[None].float().to(a.device)
            pred = g.predict(images, state)[0]
            f_mse.append(float(((pred - par_true) ** 2).mean()))
            m_mse.append(float((par_true ** 2).mean()))
            # local hard negatives: same episode, ego chunk shifted in time
            negs = torch.stack([ego_true] + [(torch.from_numpy(acts[0][t + s:t + s + H]).to(a.device)
                                              - g.mean[0]) / g.scale[0] for s in shifts])
            local.append(int(g.scores(negs, par_true[None])[:, 0].argmax() == 0))
            dist = ((cand - ego_true) ** 2).mean((1, 2))
            spread.append(float(cand.std(0, unbiased=False).mean()))
            choice = dict(first=0,
                          mean=int(g.scores(cand, torch.zeros_like(pred)[None])[:, 0].argmax()),
                          guided=int(g.scores(cand, pred[None])[:, 0].argmax()),
                          true_partner=int(g.scores(cand, par_true[None])[:, 0].argmax()),
                          oracle=int(dist.argmin()))
            for m, i in choice.items():
                sel[m].append(float(dist[i]))
            sel["random_avg"].append(float(dist.mean()))
            agree.append(int(choice["guided"] == choice["mean"]))
            gs = g.scores(cand, pred[None])[:, 0].sort(descending=True).values
            margin.append(float(gs[0] - gs[1]))
            for m in pick_same:
                pick_same[m].append(int(choice[m] == choice["oracle"]))
    fm, mm = np.mean(f_mse), np.mean(m_mse)
    print(f"windows={a.n} K={a.k} val_episodes={len(val)}")
    print(f"forecast MSE={fm:.4f} constant-mean MSE={mm:.4f} R2={1 - fm / mm:.3f}")
    print(f"local: true partner prefers true ego chunk over +-1..3-step shifts in {np.mean(local):.1%} "
          f"(chance {1 / (len(shifts) + 1):.1%})")
    print(f"candidate spread={np.mean(spread):.4f} (median {np.median(spread):.4f})")
    for m, v in sel.items():
        print(f"  {m:13s} distance to demo ego chunk: mean={np.mean(v):.4f} median={np.median(v):.4f}")
    for m, v in pick_same.items():
        print(f"  {m} picks the demo-closest sample {np.mean(v):.1%} (chance {1 / a.k:.1%})")
    print(f"  guided and mean pick the same sample {np.mean(agree):.1%}; guided top-2 logit margin median {np.median(margin):.4f}")
    d = np.array(sel["guided"]) - np.array(sel["mean"])
    print(f"  guided minus mean distance: mean={d.mean():.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f} (s.e.)")


if __name__ == "__main__":
    main()
