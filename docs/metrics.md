# Metrics

All metrics work on an `Episode`: per-step forces each agent puts into the shared
object (`(T, 2, 3)`, world frame, index 0 = focal agent) and the object's velocity
(`(T, 3)`). They are computed after the probe's onset unless stated.

## Probe protocol

A probe partner follows the object before `onset` (force along its velocity). After
onset it either:

- **assertive**: pushes with `lead_force` along `direction` (takes the lead), or
- **passive**: keeps following (never initiates).

Run both from the same seed and start. Pick `direction` so it disagrees with where
the focal agent is heading; trials where it already agrees are flagged
`conflict = False` and should be dropped.

## Heading authority (who decides where the object goes)

Focal heading `g` = direction of the focal agent's mean force before onset; `d` = probe
direction. For each moving step after onset, with `v` the object's unit velocity:

```
a = clip((1 + cos(v, g) - cos(v, d)) / 2, 0, 1)
```

1 = the object keeps the focal heading; 0 = it follows the probe; 0.5 = even
compromise (for `g` orthogonal to `d`). Averaged over moving steps.

## Adaptive authority span

```
span = authority(passive probe) - authority(assertive probe)
```

On a coupled object even a rigid agent loses part of its heading to an assertive
partner, because the motion is a force compromise (rigid point mass: about 0.5).
Read it by comparison under the same probes: a yielding agent has a lower assertive
authority and a larger span than a rigid one. Hypothesis to test: training against
fixed partners lowers the span over checkpoints; varied partners keep it.

## Yield latency and yield rate

A yield is the first moment after onset when the focal agent's force stays within
`cos_threshold` (default 0.7, about 45 degrees) of the probe's direction for
`hold_steps` steps, inside `window_steps`. Latency = steps from onset to the start of
that run; `None` = no yield. Yield rate = share of conflict trials with a yield.
In the spirit of the force-threshold role switching in Whitsell and Artemiadis
(ICRA 2015) and continuous role adaptation in Li et al. (T-RO 2015).

## Effort share and conflict (who does the work)

Power `p_i = f_i . v`. Useful work = positive part, opposing work = negative part.

- effort share = focal useful work / total useful work
- conflict ratio = total opposing work / total work

After Mortl et al. (IJRR 2012) and Noohi et al. (T-RO 2016). Note: effort share is
**not** a leadership measure. A yielding agent that turns with the partner pushes
along the motion and its useful work goes up. Use heading authority for "who leads".

## Statistics

`bootstrap_ci` and `paired_bootstrap_ci` (percentile, 10 000 resamples, fixed seed).
Pair by training seed and evaluation seed.

## Not covered yet

- Symmetric-convention metrics (form 2): which side was chosen, agreement rate,
  time to agree. To add with the symmetry experiment.
- Probes whose direction changes mid-episode (partner changes its mind).
