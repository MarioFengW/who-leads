# Environment contract (for the 3D env slot)

The probes and metrics need only this from an environment
(`src/who_leads/envs/base.py`):

```python
class ProbeableCarryEnv(Protocol):
    dt: float

    def reset(self, seed: int) -> CarryState: ...
    def step(self, focal_action, probe_force) -> tuple[CarryState, StepRecord, bool]: ...
```

## What the 3D env has to do

1. **Deterministic reset.** The same seed gives the same start state, so passive and
   assertive probe trials are paired.
2. **Accept a scripted partner as a force.** During probe trials the partner agent is
   replaced by the probe, which outputs a world-frame force (N) for the partner's
   grasp point. The env applies it there (for example with `xfrc_applied` on the
   partner's grasp body in MuJoCo, or by converting it into the partner's action).
3. **Report the forces both agents actually put into the object** every step in
   `StepRecord.forces` (`(2, 3)`, index 0 = focal). In MuJoCo this is the constraint
   or weld force at each grasp, not the commanded action.
4. **Report the object's linear velocity** after the step (`(3,)`).
5. **Expose `CarryState.object_velocity` and `step`** to the probe, and whatever
   observation the focal policy needs in `CarryState.observation`.
6. **Report the step's actual duration** in `StepRecord.dt` (shorter than `dt` when the
   episode ends inside the step). Work and effort use it per step.
7. **Optional `metric_axes`**: the force/velocity axes the metrics should score, e.g.
   `(0, 1)` when the object is held up and the vertical force is mostly weight support.
   Pass it as `evaluate_probe_pair(..., axes=env.metric_axes)`; without it all axes count.

Training the focal policy does not go through this contract; only evaluation with
probes does. The env can keep its own training API.

## Check before using a new env

- Run `scripts/probe_demo.py` with the new env's rigid baseline (a policy that ignores
  the partner): its assertive authority should sit near the force-compromise value and
  its yield latency should be `None`.
- Pin the upstream commit the env came from in `src/who_leads/envs/README.md`.
