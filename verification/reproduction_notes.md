# Reproduction notes

Every number in the paper that `python -m repro.run_all --verify` can recompute
is checked there, and all 64 checks pass. This file records the handful of
published values that the recomputation does **not** land on exactly, so that a
reader who diffs the repository against the paper is not left guessing whether
the gap is a bug.

Nothing below changes a conclusion of the paper. Two of the three are
presentation arithmetic; the third is a magnitude whose sign and count still
reproduce.

## 1. Per-endpoint diversity coefficients (Section 2.4)

The paper states that the diversity coefficient was positive for 19 of 21
endpoints, with PPBR_AZ (−0.175) and BBB_Martins (−1.957) as the exceptions.

What reproduces:

| quantity | published | recomputed |
|---|---|---|
| endpoints with a positive coefficient | 19 of 21 | **19 of 21** |
| the two negative endpoints | PPBR_AZ, BBB_Martins | **PPBR_AZ, BBB_Martins** |

Those two rows together mean every one of the 21 signs agrees, because the
paper describes 19 of them by sign alone. The two magnitudes below are the only
per-endpoint numbers it prints, so they are the only ones there are to check.
All 21 recomputed coefficients, with their intervals and a column naming the
two published values, are in `tables/notes_si/endpoint_diversity_coefficients.csv`.

One caveat the paper does not state: of the 19 positive coefficients, 18 have a
95% interval above zero, while HIA_Hou (+0.165, −0.042 to +0.373, p = 0.12)
does not. Its sign is positive but it is not distinguishable from zero.

What does not:

| endpoint | published | recomputed |
|---|---|---|
| PPBR_AZ | −0.175 | −0.208 |
| BBB_Martins | −1.957 | −1.148 |

`note_endpoint_diversity_coefficients` fits the primary specification within
each endpoint (`ens ~ quality + best + diversity` plus member-count effects;
the endpoint fixed effects drop out inside a single endpoint). Four candidate
specifications were tried — with and without the best-member term, with and
without member-count effects. Three of the four give 19 of 21 positive and name
the same two exceptions; none produces the two published magnitudes:

| specification | positive | PPBR_AZ | BBB_Martins |
|---|---|---|---|
| quality + best + diversity + k | 19/21 | −0.208 | −1.148 |
| quality + diversity + k | 19/21 | −0.222 | −1.706 |
| quality + best + diversity | 18/21 | −0.505 | −1.514 |
| quality + diversity | 19/21 | −0.222 | −1.706 |

The count and the identity of the exceptions are what the text argues from, and
those hold under every specification that keeps member-count effects. The two
magnitudes are quoted parenthetically and should be read as indicative.

## 2. Table S3 increment columns

Five cells of the published Table S3 differ from the full-precision increment
in the fourth decimal, because the sheet subtracts its own **rounded** means:

| row | column | published | full precision |
|---|---|---|---|
| k = 4 | matched-seed increment | 0.0186 | 0.018526 |
| k = 7 | matched-seed increment | −0.0027 | −0.002634 |
| k = 8 | seed-averaged increment | −0.0057 | −0.005759 |
| k = 8 | combined increment | −0.0135 | −0.013554 |
| k = 9 | seed-averaged increment | −0.0062 | −0.006143 |

0.8198 − 0.8012 = 0.0186, whereas 0.819762 − 0.801236 = 0.018526. The
repository reports the full-precision value. The stopping rule is unaffected:
the combined increment at k = 5 is 0.0108 either way (above ε = 0.01) and at
k = 6 it is 0.0031 either way (below ε).

## 3. Figure S4 per-bar gain

Note S1 gives Tetra-Fuse's gain over its mean member quality as 0.292, which is
0.854 − 0.562 using the rounded values. At full precision the gain is
0.85392 − 0.56247 = 0.29145, which `figures.figure_s4` prints as +0.291.

The gap decomposition in the same paragraph is unaffected: the −0.007
difference in observed gain is −0.00672 at full precision, and the +0.037
difference in mean member quality is +0.0367.

## Previously resolved

The earlier draft's Table S8 row 9 (feature-fusion member versus the fifth
member of the alternative paradigm) published 12/3/6 task wins and
+0.017 ± 0.013 across five runs, neither of which reproduced. The revision
carries the recomputed 9/10/2 and +0.014 ± 0.011, and `verify.py` now checks
all eleven Δ values of Table S2 against the published sheet.
