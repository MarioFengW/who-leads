# Stranger zoo, key 20261999 (64 BLOCKED + 32 CLEAR) 

Pre-set rule: `docs/runs-dec16/stranger-zoo/PREREG.md`. Pair score = BLOCKED success averaged over both end orders; S_r = mean pair score over partners from a different run; recipe score = mean S_r.

Panel changes (PREREG timing clause + ADDENDUM-1): st50 removed (both seeds stopped at 8M by their pre-set side-told bar, no 10M model). maug75 is description only: OPmaug75_s1 was stopped at 8M by its pre-set bar, so OPmaug75 is moved out of P (main's choice, Dec 17, same as the st50 precedent): S_r is over the other ranked robots, and OPmaug75 is listed with the extras with its scores against P.

## Recipe ranking 

| rank | recipe | recipe score % | runs' S_r % | vs plain75 |
|---|---|---|---|---|
| 1 | pgf75 | 31.8 | OPpgf75 39.4, OPpgf75_s1 24.3 | no clear difference |
| 2 | pgf | 31.4 | OPq8_n4096_pgf 34.3, OPpgf_s1 28.5 | no clear difference |
| 3 | big85 | 30.0 | OPu_big85 36.0, OPu_big85_s1 24.0 | no clear difference |
| 4 | stsym | 29.6 | OPstsym 40.2, OPstsym_s1 19.1 | no clear difference |
| 5 | sym75 | 28.6 | OPsym75 37.9, OPsym75_s1 34.1, OPsym75_s2 13.9 | no clear difference |
| 6 | plain75 | 27.4 | OPu_big75r 31.0, OFbig75r_s1 22.5, OPu_big75r_s2 28.8 | baseline |

Footnote: pgf differs from plain75 in input AND blocked-share recipe (its BLOCKED share ramps to the default 50%, practice posts not enlarged to 0.70 m); the rule is applied as written.

Chance (said in advance): with no real difference, 'better' by luck about 1 in 10 per recipe, 'worse' 1 in 10; about one luck call expected over 6 recipes. ADDENDUM-1: pgf75 added, sym75 has 3 seeds (3 vs 3 seeds: 'better' by luck 1 in 20). After st50 and maug75 left the ranking, 5 recipes are compared with plain75. Dev results, not claims.

## Per robot (description only beyond S_r)

| robot | recipe | S_r % (partners) | self % | stranger minus self | same-recipe strangers % | other-recipe strangers % | self habit (clean BLOCKED passes L/R) |
|---|---|---|---|---|---|---|---|
| OPu_big75r | plain75 | 31.0 (13/13) | 85.9 | -54.9 | 23.8 | 32.3 | R 0/56 |
| OFbig75r_s1 | plain75 | 22.5 (13/13) | 45.3 | -22.8 | 19.9 | 22.9 | l 21/8 |
| OPu_big75r_s2 | plain75 | 28.8 (13/13) | 59.4 | -30.6 | 21.1 | 30.2 | ? 22/16 |
| OPu_big85 | big85 | 36.0 (13/13) | 78.1 | -42.1 | 12.5 | 38.0 | ? 30/23 |
| OPu_big85_s1 | big85 | 24.0 (13/13) | 67.2 | -43.1 | 12.5 | 25.0 | l 28/15 |
| OPsym75 | sym75 | 37.9 (13/13) | 79.7 | -41.8 | 43.0 | 36.9 | l 31/20 |
| OPsym75_s1 | sym75 | 34.1 (13/13) | 73.4 | -39.4 | 35.2 | 33.9 | ? 25/22 |
| OPsym75_s2 | sym75 | 13.9 (13/13) | 64.1 | -50.1 | 29.7 | 11.1 | ? 19/22 |
| OPstsym | stsym | 40.2 (13/13) | 90.6 | -50.4 | 3.1 | 43.3 | ? 29/29 |
| OPstsym_s1 | stsym | 19.1 (13/13) | 54.7 | -35.6 | 3.1 | 20.4 | ? 18/17 |
| OPq8_n4096_pgf | pgf | 34.3 (13/13) | 81.2 | -47.0 | 33.6 | 34.3 | L 51/1 |
| OPpgf_s1 | pgf | 28.5 (13/13) | 59.4 | -30.9 | 33.6 | 28.1 | L 38/0 |
| OPpgf75 | pgf75 | 39.4 (13/13) | 100.0 | -60.6 | 22.7 | 40.8 | R 6/58 |
| OPpgf75_s1 | pgf75 | 24.3 (13/13) | 37.5 | -13.2 | 22.7 | 24.4 | L 27/2 |

## Stranger episodes per robot: CLEAR success and how BLOCKED episodes fail (description only)

| robot | stranger CLEAR success % | BLOCKED: success / collision / detach / timeout / other | BLOCKED crash before passing (split) | straddle (robots went opposite sides) |
|---|---|---|---|---|
| OPu_big75r | 73.0 | 31 / 62 / 0 / 7 / 0 (n=1664) | 58% | 0% |
| OFbig75r_s1 | 59.0 | 22 / 65 / 3 / 10 / 0 (n=1664) | 60% | 0% |
| OPu_big75r_s2 | 69.6 | 29 / 64 / 0 / 7 / 0 (n=1664) | 59% | 0% |
| OPu_big85 | 70.6 | 36 / 57 / 0 / 7 / 0 (n=1664) | 53% | 0% |
| OPu_big85_s1 | 62.5 | 24 / 62 / 0 / 14 / 0 (n=1664) | 55% | 0% |
| OPsym75 | 74.5 | 38 / 55 / 0 / 7 / 0 (n=1664) | 49% | 0% |
| OPsym75_s1 | 76.6 | 34 / 59 / 0 / 7 / 0 (n=1664) | 52% | 0% |
| OPsym75_s2 | 42.1 | 14 / 66 / 0 / 20 / 0 (n=1664) | 54% | 0% |
| OPstsym | 76.7 | 40 / 53 / 0 / 6 / 0 (n=1664) | 49% | 0% |
| OPstsym_s1 | 76.0 | 19 / 75 / 1 / 5 / 0 (n=1664) | 71% | 0% |
| OPq8_n4096_pgf | 76.8 | 34 / 58 / 0 / 7 / 0 (n=1664) | 54% | 0% |
| OPpgf_s1 | 74.3 | 28 / 65 / 0 / 7 / 0 (n=1664) | 60% | 0% |
| OPpgf75 | 81.1 | 39 / 55 / 1 / 5 / 0 (n=1664) | 50% | 0% |
| OPpgf75_s1 | 66.7 | 24 / 68 / 0 / 8 / 0 (n=1664) | 61% | 0% |

## Pair matrix: BLOCKED pair score % (both end orders averaged; diagonal = self-play)

| | big75r | OFbig75r_s1 | big75r_s2 | big85 | big85_s1 | sym75 | sym75_s1 | sym75_s2 | stsym | stsym_s1 | q8_pgf | pgf_s1 | pgf75 | pgf75_s1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| big75r | 85.9 | 22.7 | 25.0 | 60.2 | 18.8 | 43.0 | 28.1 | 10.9 | 60.2 | 21.1 | 29.7 | 2.3 | 69.5 | 11.7 |
| OFbig75r_s1 | 22.7 | 45.3 | 17.2 | 23.4 | 37.5 | 18.8 | 24.2 | 5.5 | 19.5 | 20.3 | 14.1 | 35.2 | 22.7 | 31.2 |
| big75r_s2 | 25.0 | 17.2 | 59.4 | 25.0 | 19.5 | 32.8 | 49.2 | 23.4 | 21.9 | 39.8 | 27.3 | 43.0 | 23.4 | 26.6 |
| big85 | 60.2 | 23.4 | 25.0 | 78.1 | 12.5 | 45.3 | 27.3 | 7.0 | 71.1 | 4.7 | 69.5 | 18.0 | 75.8 | 28.1 |
| big85_s1 | 18.8 | 37.5 | 19.5 | 12.5 | 67.2 | 25.8 | 33.6 | 7.8 | 14.8 | 25.8 | 22.7 | 34.4 | 21.1 | 38.3 |
| sym75 | 43.0 | 18.8 | 32.8 | 45.3 | 25.8 | 79.7 | 48.4 | 37.5 | 66.4 | 10.9 | 57.0 | 39.1 | 48.4 | 18.8 |
| sym75_s1 | 28.1 | 24.2 | 49.2 | 27.3 | 33.6 | 48.4 | 73.4 | 21.9 | 32.0 | 54.7 | 23.4 | 42.2 | 26.6 | 31.2 |
| sym75_s2 | 10.9 | 5.5 | 23.4 | 7.0 | 7.8 | 37.5 | 21.9 | 64.1 | 23.4 | 0.8 | 10.2 | 8.6 | 23.4 | 0.8 |
| stsym | 60.2 | 19.5 | 21.9 | 71.1 | 14.8 | 66.4 | 32.0 | 23.4 | 90.6 | 3.1 | 74.2 | 28.1 | 83.6 | 24.2 |
| stsym_s1 | 21.1 | 20.3 | 39.8 | 4.7 | 25.8 | 10.9 | 54.7 | 0.8 | 3.1 | 54.7 | 2.3 | 27.3 | 9.4 | 27.3 |
| q8_pgf | 29.7 | 14.1 | 27.3 | 69.5 | 22.7 | 57.0 | 23.4 | 10.2 | 74.2 | 2.3 | 81.2 | 33.6 | 62.5 | 18.8 |
| pgf_s1 | 2.3 | 35.2 | 43.0 | 18.0 | 34.4 | 39.1 | 42.2 | 8.6 | 28.1 | 27.3 | 33.6 | 59.4 | 22.7 | 35.9 |
| pgf75 | 69.5 | 22.7 | 23.4 | 75.8 | 21.1 | 48.4 | 26.6 | 23.4 | 83.6 | 9.4 | 62.5 | 22.7 | 100.0 | 22.7 |
| pgf75_s1 | 11.7 | 31.2 | 26.6 | 28.1 | 38.3 | 18.8 | 31.2 | 0.8 | 24.2 | 27.3 | 18.8 | 35.9 | 22.7 | 37.5 |

## Stranger pairs grouped by training seed (description only; seed read from the run name, no suffix = 0)

| group | pairs | mean pair score % | min-max % |
|---|---|---|---|
| different recipe, seeds 0 and 0 | 15 | 61.1 | 29.7-83.6 |
| different recipe, seeds 0 and 1 | 30 | 20.0 | 2.3-39.1 |
| different recipe, seeds 0 and 2 | 10 | 20.5 | 7.0-32.8 |
| different recipe, seeds 1 and 1 | 15 | 33.3 | 20.3-54.7 |
| different recipe, seeds 1 and 2 | 10 | 20.2 | 0.8-49.2 |
| different recipe, seeds 2 and 2 | 1 | 23.4 | 23.4-23.4 |
| same recipe, different seed | 10 | 24.5 | 3.1-48.4 |

## Description-only robots vs the ranked panel P (OPmaug75, moved out of P by the timing rule, and the extras)

| robot | self % | mean pair score vs P % (partners done) | stranger CLEAR % |
|---|---|---|---|
| OPmaug75 | 71.9 | 38.4 (14/14) | 63.5 |
| OPc85_s0 | 96.9 | 34.0 (14/14) | 76.6 |
| OPc85_s1 | 76.6 | 26.6 (14/14) | 61.7 |
| OPpgf_c | 92.2 | 40.3 (14/14) | 79.5 |
