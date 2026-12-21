"""Unified Form 1 (ProbeTidyCarry) & Form 2 (Symmetry) evaluator for TidyCarry policies.

Accepts any focal policy specification:
  - ``rigid:heading``       RigidHeadingFocal baseline (from ``probe.py``)
  - ``scripted:<style>``    Scripted partner (``easy``, ``firm``, ``mild``, ``changer``)
  - ``act:<path.pt>``       TidyCarryACT imitation checkpoint (from ``experiments/tidycarry_il``)
  - ``rolecarry:<path.pt>`` Ryan's ``rolecarry-actor-v1`` PPO checkpoint (``uuuu9923/zsc-carry``)
  - ``sb3:<path.zip>``      Stable-Baselines3 PPO checkpoint (Lucas's ``crasni/adaptive`` format)

Usage:
  python scripts/eval_tidycarry_probes.py --policies rigid:heading scripted:firm scripted:mild \\
      --n-probe 20 --n-sym 24 --out results/tidycarry_probes/demo.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from who_leads.envs.tidycarry import contract_check
from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs
from who_leads.envs.tidycarry.partners import STYLES, Scripted
from who_leads.envs.tidycarry.probe import FollowBarFocal, ProbeTidyCarry, RigidHeadingFocal
from who_leads.envs.tidycarry.scene import scene_from_seed
from who_leads.metrics.authority import evaluate_probe_pair, evaluate_switch_probe
from who_leads.metrics.stats import bootstrap_ci
from who_leads.metrics.symmetry import (
    SymmetryEpisode,
    chosen_side,
    summarize_symmetry,
    time_to_agree,
)
from who_leads.metrics.yielding import YieldCriterion, yield_rate
from who_leads.probes.partner import make_probe_pair, make_switch_probe_pair
from who_leads.probes.rolecarry_adapter import RoleCarryFocalPolicy
from who_leads.probes.run import run_probe_trial
from who_leads.types import CarryState

PROBE_STEPS = contract_check.STEPS  # 125 (5 s at 25 Hz)
PROBE_ONSET = contract_check.ONSET  # 25 (1 s)
PROBE_SWITCH = 115  # 4.6 s (for mid-episode switch probe)
SWITCH_STEPS = 225  # 9 s
PROBE_LEAD_FORCE = contract_check.LEAD_FORCE  # 1.0 N
PROBE_FOLLOW_GAIN = 0.5
CRITERION: YieldCriterion = contract_check.CRITERION  # includes min_force=0.5 N floor


class ScriptedFocalAdapter:
    """Adapts a ``Scripted`` partner to the ``FocalPolicy`` protocol on ``ProbeTidyCarry``."""

    def __init__(self, style: str, env_holder: list[TidyCarryEnv], seed: int = 0):
        self.style = style
        self.env_holder = env_holder
        self.seed = seed
        self._agent = Scripted(style)
        self._reset_done = False

    def reset_for_seed(self, seed: int) -> None:
        self._agent = Scripted(self.style)
        self._reset_done = False
        self.seed = seed

    def act(self, state: CarryState) -> np.ndarray:
        env = self.env_holder[0]
        if not self._reset_done or state.step == 0:
            self._agent.reset(env, seat=0, rng=np.random.default_rng(self.seed))
            self._reset_done = True
        return self._agent.act(env)


class ACTFocalPolicy:
    """Loads a ``TidyCarryACT`` checkpoint and exposes ``reset()``, ``act_obs()``, ``act()``."""

    def __init__(self, ckpt_path: Path, device: str = "cpu"):
        import torch

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ck["cfg"]
        self.norm = ck["norm"]
        self.dev = torch.device(device)
        self.model = _build_tidy_act(self.cfg).to(self.dev).eval()
        self.model.load_state_dict(ck["state"])
        self.exec_h = int(self.cfg["exec_h"])
        self.hist_len = int(self.cfg["hist_len"])
        self.reset()

    def reset(self) -> None:
        self._hist: list[np.ndarray] = []
        self._chunk: np.ndarray | None = None
        self._idx = 0

    def act_obs(self, obs: np.ndarray) -> np.ndarray:
        import torch

        o = np.asarray(obs, dtype=np.float32)
        if not self._hist:
            self._hist = [o.copy() for _ in range(self.hist_len)]
        else:
            self._hist = [*self._hist[-(self.hist_len - 1) :], o]
        if self._chunk is None or self._idx >= self.exec_h:
            arr = (np.stack(self._hist[-self.hist_len :], axis=0) - self.norm["o_mean"]) / (
                self.norm["o_std"]
            )
            x = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).to(self.dev)
            with torch.no_grad():
                pred = self.model(x)[0].cpu().numpy()
            self._chunk = np.clip(pred * self.norm["a_std"] + self.norm["a_mean"], -1.0, 1.0)
            self._idx = 0
        a = self._chunk[self._idx].astype(np.float64)
        self._idx += 1
        return a

    def act(self, state: CarryState) -> np.ndarray:
        if state.step == 0:
            self.reset()
        return self.act_obs(state.observation)


class SB3FocalPolicy:
    """Adapter for Lucas's SB3 PPO checkpoints via ``cross_eval.ModelSeat``."""

    def __init__(
        self,
        zip_path: Path,
        env_holder: list[TidyCarryEnv],
        mirrored: bool = False,
    ):
        import sys

        tc_dir = str(Path(__file__).resolve().parent / "tidycarry")
        if tc_dir not in sys.path:
            sys.path.insert(0, tc_dir)
        from cross_eval import ModelSeat
        from train_ppo import _obs as tc_obs

        self.env_holder = env_holder
        self.seat = ModelSeat(str(zip_path), mirrored=mirrored)
        self._tc_obs = tc_obs
        self._reset_done = False
        self._prev_act: np.ndarray | None = None
        self._seat_idx = 0

    def reset_for_seed(self, seed: int) -> None:
        del seed
        self._reset_done = False
        self._prev_act = None

    def reset_for_env(self, env: TidyCarryEnv, seat_idx: int) -> None:
        self._seat_idx = seat_idx
        self.seat.reset(env, seat_idx, None)
        self._reset_done = True
        self._prev_act = None

    def act_env(self, env: TidyCarryEnv, obs: np.ndarray, seat_idx: int) -> np.ndarray:
        if not self._reset_done or env.decisions == 0:
            self.reset_for_env(env, seat_idx)
        o = self._tc_obs(env, obs)
        return np.clip(np.asarray(self.seat.act(env, o), dtype=np.float64), -1.0, 1.0)

    def push_env(self, obs: np.ndarray, act_2x3: np.ndarray) -> None:
        self.seat.push(obs, np.clip(act_2x3, -1.0, 1.0))

    def act(self, state: CarryState) -> np.ndarray:
        env = self.env_holder[0]
        obs_2x93 = env.observe(env.raw_state())
        if not self._reset_done or state.step == 0:
            self.reset_for_env(env, 0)
        elif self._prev_act is not None:
            both = np.zeros((2, 3), dtype=np.float32)
            both[0] = self._prev_act
            self.seat.push(obs_2x93, np.clip(both, -1.0, 1.0))
        o = self._tc_obs(env, obs_2x93)
        a = np.clip(np.asarray(self.seat.act(env, o), dtype=np.float64), -1.0, 1.0)
        self._prev_act = a.astype(np.float32)
        return a


def _build_tidy_act(cfg: dict):
    import torch
    import torch.nn as nn

    class TidyCarryACT(nn.Module):
        def __init__(
            self,
            obs_dim: int,
            act_dim: int,
            hist_len: int,
            chunk_k: int,
            d_model: int,
            num_enc_layers: int,
            num_dec_layers: int,
            nhead: int = 4,
            dropout: float = 0.05,
        ):
            super().__init__()
            self.obs_proj = nn.Sequential(
                nn.Linear(obs_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.hist_pos = nn.Parameter(torch.randn(1, hist_len, d_model) * 0.02)
            self.query_embed = nn.Parameter(torch.randn(1, chunk_k, d_model) * 0.02)
            enc = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc, num_layers=num_enc_layers)
            dec = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.decoder = nn.TransformerDecoder(dec, num_layers=num_dec_layers)
            self.head = nn.Linear(d_model, act_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.obs_proj(x) + self.hist_pos
            mem = self.encoder(h)
            q = self.query_embed.expand(x.size(0), -1, -1)
            out = self.decoder(q, mem)
            return self.head(out)

    return TidyCarryACT(
        obs_dim=int(cfg["obs_dim"]),
        act_dim=int(cfg["act_dim"]),
        hist_len=int(cfg["hist_len"]),
        chunk_k=int(cfg["chunk_k"]),
        d_model=int(cfg["d_model"]),
        num_enc_layers=int(cfg["num_enc_layers"]),
        num_dec_layers=int(cfg["num_dec_layers"]),
    )


def _orthogonal_probe_dir(seed: int, task: str = "T1") -> tuple[float, float, float]:
    """Sideways direction perpendicular to the bar's initial axis (matches contract_check.py)."""
    side = 1 if seed % 2 == 0 else -1
    yaw = scene_from_seed(task, seed).start_yaw + side * (np.pi / 2.0)
    return (float(np.cos(yaw)), float(np.sin(yaw)), 0.0)


def _safe_ci(vals: list[float]) -> tuple[float, float, float]:
    clean = [v for v in vals if not np.isnan(v)]
    if not clean:
        return (float("nan"), float("nan"), float("nan"))
    return bootstrap_ci(clean, n_boot=5000, seed=0)


def eval_form1_probes(
    spec: str, n_seeds: int = 20, seed_start: int = 0, device: str = "cpu"
) -> dict:
    probe_env = ProbeTidyCarry(task="T1")
    holder = [probe_env.env]
    focal = _load_focal(spec, holder, device=device)

    pair_results = []
    switch_results = []
    role_passive_means: list[float] = []
    role_assertive_means: list[float] = []
    for seed in range(seed_start, seed_start + n_seeds):
        d1 = _orthogonal_probe_dir(seed, task="T1")
        d2 = (-d1[0], -d1[1], 0.0)
        passive, assertive = make_probe_pair(
            onset=PROBE_ONSET,
            direction=d1,
            lead_force=PROBE_LEAD_FORCE,
            follow_gain=PROBE_FOLLOW_GAIN,
        )
        _, switching = make_switch_probe_pair(
            onset=PROBE_ONSET,
            switch_step=PROBE_SWITCH,
            direction_first=d1,
            direction_second=d2,
            lead_force=PROBE_LEAD_FORCE,
            follow_gain=PROBE_FOLLOW_GAIN,
        )
        if hasattr(focal, "reset_for_seed"):
            focal.reset_for_seed(seed)
        ep_p = run_probe_trial(probe_env, focal, passive, steps=PROBE_STEPS, seed=seed)
        if isinstance(focal, RoleCarryFocalPolicy) and focal.role_trace:
            # Post-onset role-head estimate (after PROBE_ONSET // action_repeat decisions)
            cut = max(1, PROBE_ONSET // max(1, focal.action_repeat))
            tail = focal.role_trace[cut:] or focal.role_trace
            role_passive_means.append(float(np.mean(tail)))
        if hasattr(focal, "reset_for_seed"):
            focal.reset_for_seed(seed)
        ep_a = run_probe_trial(probe_env, focal, assertive, steps=PROBE_STEPS, seed=seed)
        if isinstance(focal, RoleCarryFocalPolicy) and focal.role_trace:
            cut = max(1, PROBE_ONSET // max(1, focal.action_repeat))
            tail = focal.role_trace[cut:] or focal.role_trace
            role_assertive_means.append(float(np.mean(tail)))
        pair_results.append(
            evaluate_probe_pair(ep_p, ep_a, assertive, CRITERION, axes=probe_env.metric_axes)
        )
        if hasattr(focal, "reset_for_seed"):
            focal.reset_for_seed(seed)
        ep_sw = run_probe_trial(probe_env, focal, switching, steps=SWITCH_STEPS, seed=seed)
        switch_results.append(
            evaluate_switch_probe(ep_sw, switching, CRITERION, axes=probe_env.metric_axes)
        )

    conflicts = [r for r in pair_results if r.conflict and not np.isnan(r.span)]
    use = conflicts if conflicts else [r for r in pair_results if not np.isnan(r.span)]
    span_ci = _safe_ci([r.span for r in use])
    auth_p = _safe_ci([r.authority_passive for r in use])
    auth_a = _safe_ci([r.authority_assertive for r in use])
    conf_r = _safe_ci([r.conflict_ratio_assertive for r in use])
    lats = [r.yield_latency for r in use]
    sw_lats_1 = [r.yield_latency_first for r in switch_results if r.conflict_first]
    sw_lats_2 = [r.yield_latency_second for r in switch_results if r.conflict_second]
    res = {
        "n_trials": len(pair_results),
        "n_conflict": len(conflicts),
        "authority_passive": auth_p,
        "authority_assertive": auth_a,
        "authority_span": span_ci,
        "yield_rate": yield_rate(lats) if lats else float("nan"),
        "median_yield_latency_steps": (
            float(np.median([x for x in lats if x is not None]))
            if any(x is not None for x in lats)
            else None
        ),
        "conflict_ratio_assertive": conf_r,
        "switch_yield_rate_phase1": yield_rate(sw_lats_1) if sw_lats_1 else float("nan"),
        "switch_yield_rate_phase2": yield_rate(sw_lats_2) if sw_lats_2 else float("nan"),
    }
    if role_passive_means and role_assertive_means:
        res["role_hat_passive"] = _safe_ci(role_passive_means)
        res["role_hat_assertive"] = _safe_ci(role_assertive_means)
    return res


def _load_focal(spec: str, env_holder: list[TidyCarryEnv], device: str = "cpu"):
    if spec == "rigid:heading":
        return RigidHeadingFocal()
    if spec == "compliant:bar":
        return FollowBarFocal()
    if spec.startswith("scripted:"):
        return ScriptedFocalAdapter(spec.split(":", 1)[1], env_holder)
    if spec.startswith("act:"):
        return ACTFocalPolicy(Path(spec.split(":", 1)[1]), device=device)
    if spec.startswith("rolecarry:"):
        return RoleCarryFocalPolicy(Path(spec.split(":", 1)[1]), env_holder, device=device)
    if spec.startswith("sb3:"):
        return SB3FocalPolicy(Path(spec.split(":", 1)[1]), env_holder)
    raise ValueError(f"unsupported policy spec {spec!r}")


def _run_tidy_pair_episode(
    env: TidyCarryEnv, seed: int, actor0, actor1
) -> SymmetryEpisode:
    obs, _ = env.reset(seed=seed)
    bar_xy: list[np.ndarray] = []
    forces: list[np.ndarray] = []
    dts: list[float] = []
    info = {"outcome": "timeout"}

    for _ in range(1200):
        raw = env.raw_state()
        bar_xy.append(raw["bar_pos"][:2].copy())
        a0 = actor0(env, obs[0])
        a1 = actor1(env, obs[1])
        obs, _, term, trunc, info = env.step(np.stack([a0, a1], axis=0))
        forces.append(env.wrenches()[:, :3].copy())
        dts.append(float(env.step_dt))
        if term or trunc:
            break

    side = None
    if env.scene.obstacles:
        side = chosen_side(
            np.asarray(bar_xy),
            env.scene.start_center,
            env.scene.goal,
            env.scene.obstacles[0].center,
        )
    tta = time_to_agree(np.asarray(forces), np.asarray(dts), axes=(0, 1)) if forces else None
    outcome = str(info.get("outcome", "timeout"))
    return SymmetryEpisode(
        seed=seed,
        success=(outcome == "success"),
        outcome=outcome,
        chosen_side=side,
        agreed=(tta is not None),
        time_to_agree_s=tta,
    )


def eval_form2_symmetry(
    spec: str, n_seeds: int = 24, seed_start: int = 2000, device: str = "cpu"
) -> dict:
    """Evaluate Form 2 symmetry metrics against self, mirror-self, and all scripted partners."""
    if spec in ("rigid:heading", "compliant:bar"):
        return {}
    env = TidyCarryEnv("T1")
    out: dict = {}

    def make_actor(policy_spec: str, seat: int, mirrored: bool = False):
        if policy_spec.startswith("scripted:"):
            style = policy_spec.split(":", 1)[1]
            ag = Scripted(style)
            state = {"done": False}

            def _call(e, o):
                if not state["done"] or e.decisions == 0:
                    ag.reset(e, seat=seat, rng=np.random.default_rng(e.scene.seed + 17 * seat))
                    state["done"] = True
                return ag.act(e)

            return _call

        if policy_spec.startswith("rolecarry:"):
            pol = RoleCarryFocalPolicy(
                Path(policy_spec.split(":", 1)[1]), [env], device=device, mirrored=mirrored
            )

            def _call(e, o):
                del o
                return pol.act_env(e, seat=seat)

            return _call

        pol = _load_focal(policy_spec, [env], device=device)

        def _call(e, o):
            if e.decisions == 0 and hasattr(pol, "reset"):
                pol.reset()
            inp = mirror_obs(o) if mirrored else o
            act = pol.act_obs(inp)
            return mirror_action(act) if mirrored else act

        return _call

    partners = [("self", spec, False), ("mirror_self", spec, True)] + [
        (st, f"scripted:{st}", False) for st in STYLES
    ]
    for pname, pspec, is_mir in partners:
        eps = []
        for seed in range(seed_start, seed_start + n_seeds):
            a0 = make_actor(spec, seat=0, mirrored=False)
            a1 = make_actor(pspec, seat=1, mirrored=is_mir)
            eps.append(_run_tidy_pair_episode(env, seed, a0, a1))
        out[pname] = asdict(summarize_symmetry(eps, n_boot=5000, seed=0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--n-probe", type=int, default=20)
    ap.add_argument("--n-sym", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    results: dict = {}
    for spec in args.policies:
        f1 = eval_form1_probes(spec, n_seeds=args.n_probe, device=args.device)
        f2 = eval_form2_symmetry(spec, n_seeds=args.n_sym, device=args.device)
        results[spec] = {"form1_probes": f1, "form2_symmetry": f2}
        sp = f1["authority_span"]
        print(
            f"[{spec}] Form1 span={sp[0]:+.2f} [{sp[1]:+.2f},{sp[2]:+.2f}] "
            f"yield={100 * f1['yield_rate']:.0f}% sw2={100 * f1['switch_yield_rate_phase2']:.0f}%",
            flush=True,
        )
        if f2:
            brief = " ".join(f"{k}:{100 * v['success_rate'][0]:.0f}%" for k, v in f2.items())
            print(f"   Form2 succ -> {brief}", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
