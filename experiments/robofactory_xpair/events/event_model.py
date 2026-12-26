"""Event probabilities as an extra input to a frozen RoboFactory diffusion policy."""
import torch
from torch import nn
from torch.nn import functional as F

HISTORY, FUTURE, DIM = 3, 6, 8
EVENTS = ("none", "close_0_1", "close_2_5", "open_0_1", "open_2_5")
LOCAL = ("base", "prior", "soft", "map", "multi")


def pixels(rgb):
    """Cache low-resolution uint8 frames. Use identical rounding in deployment."""
    return F.interpolate(rgb.float(), (64, 80), mode="area").round().clamp(0, 255).byte()


class EventModel(nn.Module):
    def __init__(self, width, proprio=False, motion=False, center=False):
        super().__init__()
        self.proprio = proprio
        self.motion = motion
        # Centered adapters see p - prior, so they cannot learn a constant
        # shift: prior mode reproduces the base DP exactly.
        self.center = center
        self.register_buffer("prior", torch.full((len(EVENTS),), 1 / len(EVENTS)))
        if not proprio:
            self.vision = nn.Sequential(
                nn.Conv2d(3 * HISTORY, 32, 5, 2, 2), nn.SiLU(),
                nn.Conv2d(32, 48, 3, 2, 1), nn.SiLU(),
                nn.Conv2d(48, 64, 3, 2, 1), nn.SiLU(),
                nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten())
        self.classifier = nn.Sequential(
            nn.Linear(HISTORY * DIM + (0 if proprio else 1280), 192),
            nn.SiLU(), nn.Dropout(0.1), nn.Linear(192, len(EVENTS)))
        # Zero initialization reproduces the base U-Net before adaptation.
        self.adapter = nn.Linear(len(EVENTS), width, bias=False)
        nn.init.zeros_(self.adapter.weight)

    def forward(self, rgb, state):
        if self.motion:
            # Keep the latest pose and make small approach velocities visible.
            state = torch.cat((state[:, -1:], 25 * state.diff(dim=1)), dim=1)
        x = state.flatten(1)
        if not self.proprio:
            frames = rgb.float() / 255
            if self.motion:
                frames = torch.cat((frames[:, -1:], 16 * frames.diff(dim=1)), dim=1)
            x = torch.cat([x, self.vision(frames.flatten(1, 2))], 1)
        return self.classifier(x)

    def condition(self, context, probabilities):
        if self.center:
            probabilities = probabilities - self.prior
        return context + self.adapter(probabilities)


def check_policy(base):
    if (base.horizon, base.n_obs_steps, base.action_dim) != (8, HISTORY, DIM) or (
            not base.obs_as_global_cond or base.n_action_steps < FUTURE
            or base.noise_scheduler.config.prediction_type != "epsilon"):
        raise ValueError("Requires RoboFactory's 8-step, global-condition Panda epsilon DP")


def encode(base, rgb, positions):
    """One feature vector per frame, matching the DP's own preprocessing."""
    obs = base.normalizer.normalize({"head_cam": rgb.float(), "agent_pos": positions.float()})
    return base.obs_encoder(obs), obs["agent_pos"]


def denoise_loss(base, context, actions, noise, times):
    noisy = base.noise_scheduler.add_noise(actions, noise, times)
    pred = base.model(noisy, times, global_cond=context)
    # Only the six commands that will execute enter the objective.
    return (pred[:, -FUTURE:] - noise[:, -FUTURE:]).square().mean((1, 2))


def draw(base, context, seed):
    zeros = context.new_zeros(len(context), base.horizon, DIM)
    generator = torch.Generator(device=context.device).manual_seed(seed)
    sample = base.conditional_sample(zeros, zeros.bool(), global_cond=context,
                                     generator=generator, **base.kwargs)
    return sample


def medoid(candidates, weights):
    """Choose an actual proposal minimizing posterior expected squared action error."""
    flat = candidates[:, :, -FUTURE:].flatten(2)
    distances = (flat[:, :, None] - flat[:, None, :]).square().mean(-1)
    costs = (distances * weights[:, None, :]).sum(-1)
    return costs.argmin(1)


@torch.no_grad()
def generate(base, net, context, prob, mode, seed, k=3, oracle=None):
    if mode == "base":
        return draw(base, context, seed), {}
    if mode == "multi":
        if not 1 <= k <= len(EVENTS):
            raise ValueError("Invalid event count")
        # Exclude labels never observed in training, e.g. opening on Lift Barrier.
        k = min(k, int((net.prior > 0).sum()))
        weights, ids = prob.masked_fill(net.prior == 0, -1).topk(k)
        weights = weights / weights.sum(1, keepdim=True)
        # Common random numbers isolate changes due to event conditioning.
        candidates = torch.stack([
            draw(base, net.condition(context, F.one_hot(i, len(EVENTS)).float()), seed)
            for i in ids.unbind(1)], 1)
        choice = medoid(candidates, weights)
        rows = torch.arange(len(context), device=context.device)
        trace = {"event": ids[rows, choice], "mass": prob.gather(1, ids).sum(1),
                 "spread": candidates[:, :, -FUTURE:].std(1, unbiased=False).mean((1, 2))}
        return candidates[rows, choice], trace
    if mode == "prior":
        prob = net.prior.expand_as(prob)
    elif mode == "map":
        prob = F.one_hot(prob.argmax(1), len(EVENTS)).float()
    elif mode == "oracle":
        if oracle is None:
            raise ValueError("Oracle requires explicit recorded events")
        prob = F.one_hot(oracle, len(EVENTS)).float()
    elif mode != "soft":
        raise ValueError(mode)
    return draw(base, net.condition(context, prob), seed), {}


def load_net(path, base, arm, checkpoint):
    check_policy(base)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (payload["arm"], payload["checkpoint"], tuple(payload["events"])) != (arm, checkpoint, EVENTS):
        raise ValueError("Guide arm, checkpoint path suffix or event vocabulary mismatch")
    net = EventModel(base.obs_feature_dim * HISTORY, payload["proprio"],
                     motion=payload.get("motion", False), center=payload.get("center", False))
    net.load_state_dict(payload["state"])
    return net.to(base.device).eval(), payload
