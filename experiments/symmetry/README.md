# Form 2: both yield or both pick differently (symmetric convention)

Hypothesis: when the task has interchangeable choices (left or right of a post),
independently trained pairs fail by choosing differently, and yielding alone does not
fix it; breaking the symmetry does.

Design (not run yet):

1. Same task with and without the post (symmetric choice on or off).
2. Arms: independent training; training-time mirroring (Other-Play style, Hu et al.,
   ICML 2020); assigned leader/follower roles.
3. Test: does a policy that yields well (high span in form 1) also solve the post with
   a stranger? If not, the two forms need different fixes.

Metrics to add to `who_leads.metrics`: chosen side, agreement rate, time to agree.
