"""rolecarry (uuuu9923): role-map agents for the shared TidyCarry env.

Port of the zsc-carry 2D (VMAS) research line to the 3D TidyBot carry environment of the unified
spec v3: a policy that yields to a partner's persistent intent and leads when the partner is
passive, trained against a scripted partner pool that covers the role map (authority x effort) and
switches roles mid-episode. See docs/rolecarry/README.md.

Modules:
    routes    route fields of a scene (shortest route, routes forced past each obstacle on a side)
    bank      precomputed scene banks for training
    partners  scripted role-map partners (training pool, evaluation tiers)
    features  the policy's observation (reference observation + own-force memory)
    runner    one learner + one partner on one env, and the reward
    vec       worker processes for PPO
    policy    networks, checkpoints, RoleCarryAgent (the exchange format)
    agents    baseline agents (route follower, compliant follower)
    evaluation  evaluation episodes and metrics

Needs the `rolecarry` extra (torch, scipy): `uv sync --extra rolecarry`.
"""
