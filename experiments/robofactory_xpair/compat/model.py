"""Local forecast plus a two-tower compatibility score for six Panda targets."""
import torch
from torch import nn
from torch.nn import functional as F

H, D, HISTORY = 6, 8, 3


def resize(rgb):
    return F.interpolate(rgb.float(), (64, 80), mode="area")


def tower():
    return nn.Sequential(nn.Flatten(), nn.Linear(H * D, 128), nn.SiLU(), nn.Linear(128, 64))


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(2, D))
        self.register_buffer("scale", torch.ones(2, D))
        self.vision = nn.Sequential(
            nn.Conv2d(3 * HISTORY, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten())
        self.forecast = nn.Sequential(nn.Linear(1280 + HISTORY * D, 256), nn.SiLU(),
                                      nn.Linear(256, H * D))
        self.ego, self.other = tower(), tower()

    def predict(self, images, state):
        x = self.vision(images.flatten(1, 2))
        q = (state - self.mean[0]) / self.scale[0]
        return self.forecast(torch.cat([x, q.flatten(1)], 1)).view(-1, H, D)

    def scores(self, ego, partner):
        # All pairwise logits, inputs standardized. No observation-only shortcut.
        a = F.normalize(self.ego(ego), dim=1)
        b = F.normalize(self.other(partner), dim=1)
        return (a @ b.T) / 0.07


class Rerank:
    """DPRunner adapter for batch size one. Never changes the base policy."""
    def __init__(self, base, guide, k, mode="guided", trace=None, seed=0):
        if k < 1 or mode not in ("guided", "first", "mean"):
            raise ValueError("Expected positive K and guided, first or mean")
        self.base, self.guide, self.k = base, guide, k
        self.device, self.dtype = base.device, base.dtype
        self.mode, self.trace, self.seed, self.step = mode, trace, seed, 0

    @torch.no_grad()
    def predict_action(self, obs):
        if obs["agent_pos"].shape != (1, HISTORY, D):
            raise ValueError("Expected one three-step Panda history")
        # Isolate this arm's sampling so K does not shift the partner's RNG.
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.seed + self.step)
            if devices:
                torch.cuda.default_generators[self.device.index or 0].manual_seed(self.seed + self.step)
            out = self.base.predict_action({k: v.repeat_interleave(self.k, 0) for k, v in obs.items()})
        a = out["action"]
        if a.shape != (self.k, H, D):
            raise ValueError(f"Expected K x {H} x {D} actions, got {a.shape}")
        g = self.guide
        images = resize(obs["head_cam"][0]).unsqueeze(0)
        pred = g.predict(images, obs["agent_pos"].float())
        if self.mode == "mean":
            pred = torch.zeros_like(pred)
        norm = (a - g.mean[0]) / g.scale[0]
        scores = g.scores(norm, pred)[:, 0]
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite compatibility score")
        i = 0 if self.mode == "first" else int(scores.argmax())
        if self.trace:
            self.trace(dict(step=self.step, chosen=i, scores=scores.tolist(),
                            spread=float(norm.std(0, unbiased=False).mean())))
        self.step += 1
        return {key: value[i:i+1] for key, value in out.items()}
