"""Load only aligned, complete windows. Keep the frozen image encoder out of training."""
from pathlib import Path
import numpy as np
import torch
import zarr

from event_model import encode, pixels, DIM, HISTORY, FUTURE


def event_labels(commands, target="command", tolerance=0.015):
    """Next close/open onset in six targets, or entry into its planned joint neighborhood."""
    if target not in ("command", "arrival"):
        raise ValueError(target)
    labels = np.zeros(len(commands), dtype=np.int64)
    grip = commands[:, -1]
    # -1 closed, +1 open. Trigger on leaving an endpoint, not each ramp step.
    closing = (grip[:-1] >= .99) & (grip[1:] < .99)
    opening = (grip[:-1] <= -.99) & (grip[1:] > -.99)
    onsets = np.flatnonzero(closing | opening) + 1
    for i, t in enumerate(onsets):
        start = t
        floor = onsets[i-1] + 1 if i else 0
        if target == "arrival":
            # At decision s, the most recent commanded pose is q[s-1].
            q = commands[t-1, :7]
            while start > floor + 1 and np.linalg.norm(commands[start-2, :7] - q) <= tolerance:
                start -= 1
        # A partner already in place counts as imminent through the command onset.
        s = np.arange(max(floor, start-FUTURE+1), t+1)
        labels[s] = (1 if closing[t-1] else 3) + (start-s >= 2)
    return labels


def windows(ends, episode_ids):
    starts = np.r_[0, ends[:-1]]
    return torch.cat([torch.arange(starts[e]+HISTORY, ends[e]-FUTURE+1)
                      for e in episode_ids])


def load_base(ckpt, device):
    import dill
    import hydra
    from event_model import check_policy
    payload = torch.load(ckpt, map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=None)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    base = workspace.ema_model if cfg.training.use_ema else workspace.model
    check_policy(base)
    return base.requires_grad_(False).eval().to(device)


def suffix(ckpt):
    return "/".join(Path(ckpt).parts[-2:])


class Demos:
    @torch.no_grad()
    def __init__(self, base, paths, arm, target, limit=None, encode_batch=32, forecast_only=False):
        if Path(paths[0]).resolve() == Path(paths[1]).resolve():
            raise ValueError("Use two different paired stores")
        own = zarr.open(str(paths[arm]), mode="r")
        other = zarr.open(str(paths[1-arm]), mode="r")
        ends = own["meta/episode_ends"][:].astype(np.int64)
        if (not np.array_equal(ends, other["meta/episode_ends"][:])
                or len(ends) < 2 or np.any(np.diff(np.r_[0, ends]) < HISTORY + FUTURE)):
            raise ValueError("Need matching, strictly increasing, sufficiently long episodes")
        for store in (own, other):
            if store["data/action"].shape != (ends[-1], DIM):
                raise ValueError("Expected one 8D command per frame")
        if limit is not None and not 2 <= limit <= len(ends):
            raise ValueError("Invalid episode limit")
        self.ends = ends[:limit]
        n = int(self.ends[-1])
        camera = own["data/head_camera"]
        if camera.shape != (ends[-1], 3, 240, 320) or camera.dtype != np.uint8:
            raise ValueError("Expected aligned uint8 NCHW head_camera")
        own_a = own["data/action"][:n].astype("float32")
        partner = other["data/action"][:n].astype("float32")
        if not np.isfinite(own_a).all() or not np.isfinite(partner).all():
            raise ValueError("Nonfinite demo actions")
        self.own = own_a
        self.partner = partner
        self.labels = torch.from_numpy(np.concatenate([
            event_labels(x, target) for x in np.split(partner, self.ends[:-1])]))
        # The converter duplicates action[t] in state[t]. Use the last issued
        # command rather than leaking the current target. First frames are unused.
        prev = np.roll(own_a, 1, axis=0)
        prev[np.r_[0, self.ends[:-1]]] = 0
        self.actions = base.normalizer["action"].normalize(
            torch.from_numpy(own_a).to(base.device)).cpu()
        if not forecast_only:
            self.features = torch.empty(n, base.obs_feature_dim)
        self.state = torch.empty(n, DIM)
        self.rgb = torch.empty(n, 3, 64, 80, dtype=torch.uint8)
        # Decode each 100-frame Zarr block once, independent of GPU batch size.
        for i in range(0, n, 100):
            raw = torch.from_numpy(camera[i:min(i+100, n)])
            for j in range(0, len(raw), encode_batch):
                x = raw[j:j+encode_batch].to(base.device)
                s = slice(i+j, i+j+len(x))
                self.rgb[s] = pixels(x).cpu()
                commands = torch.from_numpy(prev[s]).to(base.device)
                if forecast_only:
                    self.state[s] = base.normalizer["agent_pos"].normalize(commands).cpu()
                else:
                    f, q = encode(base, x.float()/255, commands)
                    self.features[s], self.state[s] = f.cpu(), q.cpu()

    def batch(self, t, device):
        h = t[:, None] + torch.arange(1-HISTORY, 1)
        chunk = t[:, None] + torch.arange(1-HISTORY, FUTURE)
        return tuple(x.to(device) for x in (self.features[h].flatten(1), self.rgb[h],
                                           self.state[h], self.labels[t], self.actions[chunk]))
