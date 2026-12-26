"""Both senders run before either receiver. Only the packet crosses the arm boundary."""
import os
import json
from pathlib import Path
from channel import Channel
LIFT = os.getenv('INTENT_TASK')=='lift'
import numpy as np
import torch
import eval_multi_dp as rf
from intent import Receiver, Sender


def encode(arm):
    h = arm.runner.get_n_steps_obs()
    obs = {key: torch.as_tensor(v, device=arm.policy.device) for key,v in h.items()}
    q = obs['agent_pos']
    if not LIFT:
        obs['agent_pos'] = torch.cat([q, torch.zeros_like(q)], dim=-1)
    h = arm.policy.obs_encoder(arm.policy.normalizer.normalize(obs))[None]
    return torch.nn.functional.pad(h,(0,8)) if LIFT else h


def sample(p, cond):
    data = cond.new_zeros((1,p.horizon,p.action_dim))
    pred = p.conditional_sample(data,torch.zeros_like(data,dtype=torch.bool),
                                global_cond=cond,**p.kwargs)
    return p.normalizer['action'].unnormalize(pred)[0,p.n_obs_steps-1:].cpu().numpy()


def main():
    args = rf.tyro.cli(rf.Args)
    mode = os.environ['MESSAGE']
    books = None
    if mode.startswith('bits') or mode.endswith('random'):
        books = torch.load(Path(os.environ['ADAPTER']).with_name('books.pt'),
                           map_location=os.environ['RF_POLICY_DEVICE'],weights_only=True)
    channel = Channel(mode,int(np.asarray(args.seed).flat[0]),books)
    saved = torch.load(os.environ['ADAPTER'],map_location='cpu',weights_only=True)
    arms, messages, features = [], [], []
    base = rf.DP

    class Arm(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.i = len(arms)
            arms.append(self)
            self.sender, self.receiver = Sender(), Receiver()
            for name, module in [('senders', self.sender), ('receivers',self.receiver)]:
                module.load_state_dict(saved[name][self.i])
                module.to(self.policy.device).eval()
            if self.i==1:
                torch.manual_seed(int(np.asarray(args.seed).flat[0])+50000)

        @torch.no_grad()
        def get_action(self):
            if self.i==0:
                assert not features and not messages
                for arm in arms:
                    h = encode(arm)
                    features.append(h)
                    messages.append(arm.sender.packet(h,arm.sender(h)))
            i = self.i
            level,peer = channel.receive(i,messages[i],messages[1-i])
            code = torch.tensor([level],device=self.policy.device)
            cond = self.receiver(features[i],messages[i],peer,code)
            if LIFT:
                cond = cond.view(1,3,528)[:,:,:520].flatten(1)
            action = sample(self.policy,cond)
            assert action.shape == (6,8) and np.isfinite(action).all()
            if i==1:
                features.clear()
                messages.clear()
            return action

    rf.DP = Arm
    rf.main(args)
    if os.getenv("CHANNEL_LOG"):
        Path(os.environ["CHANNEL_LOG"]).write_text(json.dumps(channel.stats()))


if __name__=='__main__':
    main()
