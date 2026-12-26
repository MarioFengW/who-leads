"""Structured, one-round exchange for two frozen RoboFactory Local diffusion policies."""
import torch
from torch import nn
import torch.nn.functional as F

DIM = 3*528


class Sender(nn.Module):
    """Predict 3 tool positions, 3 gripper states and near-term motion from own history."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM,256), nn.SiLU(),
                                 nn.Linear(256,128), nn.SiLU(), nn.Linear(128,13))

    def forward(self, history):
        return self.net(history.flatten(1))

    @staticmethod
    def packet(history, prediction):
        # The Local encoder appends 8 normalized own commands and 8 zero padding slots.
        q = history[:, -1, -16:-8]
        closed = (q[:, -1:] < 0).float()
        return torch.cat([q, closed, prediction[:, :9], prediction[:, 9:].sigmoid()], dim=1)


def forecast_loss(pred, label):
    # 10 cm units keep the coordinate and event losses on comparable scales.
    return F.smooth_l1_loss(pred[:,:9], label[:,:9]*10) + .1*F.binary_cross_entropy_with_logits(
        pred[:,9:],label[:,9:])


class Receiver(nn.Module):
    """Inject a bounded change into the original DP global conditioning vector."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(22*2+2,128), nn.SiLU(), nn.Linear(128,128),
                                 nn.SiLU(), nn.Linear(128,DIM))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, history, own, peer, mode):
        # 0 self only, 1 partner state only, 2 full packet. Apply before each denoising loop.
        present = (mode[:,None] >= 1).to(peer.dtype)
        trace = (mode[:,None] == 2).to(peer.dtype)
        x = torch.cat([own, present*peer[:,:9], trace*peer[:,9:], present, trace], dim=1)
        base = history.flatten(1)
        return base + .1*base.detach().std(1,keepdim=True).clamp_min(.05)*self.net(x).tanh()
