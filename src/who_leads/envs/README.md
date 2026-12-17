# envs

- `base.py`: the contract (`ProbeableCarryEnv`, `FocalPolicy`). See `docs/env-contract.md`.
- `toy.py`: point-mass reference env for tests. Not the research env.
- 3D research env: **slot, not added yet.** When it is added, record here:
  - upstream repository and commit it came from;
  - known fixes applied (for example, metric-inflating bugs fixed upstream);
  - the physics engine and version.
- `tidycarry/`: shared 3D carry env (draft, Lucas). Written new in this repo from
  `docs/unified-env-spec.md`; no upstream code. Physics engine: MuJoCo (`mujoco>=3.2`, tested on
  4.1 and 4.2). Usage, twist modes and every place it departs from the spec:
  `docs/unified-env/IMPLEMENTATION.md`.
