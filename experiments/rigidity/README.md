# Form 1: nobody yields (rigid authority)

Hypothesis: training against fixed partners lowers the focal policy's ability to
yield; partners that vary their initiative keep it.

Design (not run yet):

1. From one shared checkpoint, continue training with matched budgets:
   - fixed partners (as in the original training);
   - varied-initiative partners (sometimes lead, sometimes follow);
   - fixed partners plus random force and state perturbations (state-coverage control,
     after OvercookedV2, Gessler et al., ICLR 2025).
2. At several checkpoints, run paired probe trials (passive and assertive, same seeds).
3. Report heading authority, span and yield rate per checkpoint, with paired bootstrap
   intervals over training seeds.

Prediction: fixed and perturbed arms lose span with training; the varied arm keeps it.
If the perturbed arm keeps it too, the effect is state coverage, not partner variety.

Prior work to position against: Khoshnazar et al. 2026 (arXiv 2611.18491), hidden
start delay for self-play handover.
