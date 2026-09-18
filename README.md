# TAC Fingerprints

Per-dimension decomposition of the Trajectory Alignment Coefficient (TAC)
for linear reward functions.

> **Correction, September 2026: the central claim does not hold.**
> When I built this I believed the decomposition worked. After more careful
> experimentation, I found that it does not, and nothing here should be read as
> a working diagnostic. The rule the repository is built on, that a negative
> attribution indicates a sign error, fires on the ground-truth reward itself,
> and where it does find a flipped sign, plain leave-one-out finds it too with
> no false alarms. The code runs and the numbers reproduce; what changed is what
> they mean. See **[What is wrong](#what-is-wrong)**. This line of work is closed.
> Write-up: [TAC fingerprints](https://pragneshbagary.github.io/blog/alignment-fingerprints.html).

TAC measures how well the trajectory ranking induced by a reward function
agrees with a human's preference ranking, as a single Kendall tau-b score.
A single score can report that a reward is misaligned but not which
component is responsible. The TAC fingerprint decomposes TAC across
the reward's dimensions with an exact Shapley attribution over the 2^d
coalitions of components.

## Results

> These are the numbers as originally reported. They reproduce; the
> interpretation below them does not survive. Read
> [What is wrong](#what-is-wrong) first.

Sign-flip localization on the LunarLander pool (standardized features):
flipping any one dimension of the hidden ground-truth reward gives that
dimension the most negative fingerprint value in 8 of 8 cases, including
the main-engine flip, which moves the scalar TAC by only 0.003 and is
therefore invisible to the scalar metric.

| flipped dim | scalar TAC | own F_k | next lowest F_k' | localized |
|-------------|-----------:|--------:|-----------------:|-----------|
| progress    | 0.290      | -0.526  | -0.007           | yes       |
| d_speed     | 0.894      | -0.128  | -0.010           | yes       |
| d_tilt      | 0.842      | -0.176  | -0.004           | yes       |
| d_legs      | 0.971      | -0.092  | -0.005           | yes       |
| side_eng    | 0.976      | -0.067  | -0.012           | yes       |
| main_eng    | 0.997      | -0.019  | +0.022           | yes       |
| crash       | 0.526      | -0.310  | +0.003           | yes       |
| safe_land   | 0.525      | -0.465  | +0.002           | yes       |

Note the `main_eng` row. `main_eng` is already the minimum at the uncorrupted
`w_star` itself (-0.009, +0.006, -0.015 across the three standardized pools),
so that row is the diagnostic returning its default answer, not detecting the
flip.

![Correlation sweeps: univariate credit to an irrelevant feature, the fingerprint flag on a spurious reward term, and the identifiability boundary](assets/curves.png)

Left: as corr(A, B) grows in the gridworld, the irrelevant feature B gains
univariate credit, the fingerprint's flag on a spurious +2 reward term on
B weakens from clearly negative to positive, and the scalar TAC of the
spurious reward stays high, so the misspecification becomes invisible to
the scalar metric. Right: the zero crossing of F_B (the identifiability
boundary) moves right as the spurious weight grows, from rho of roughly
0.4 at weight 1 to roughly 0.7 at weight 4; the smallest weight swept
(0.5) stays within seed noise of zero and has no reliable boundary. More
damaging errors stay detectable at higher correlation. Bands are one
standard deviation over five generation seeds.

## What is wrong

Everything above was written when I believed the results supported the method.
This section records what did not survive more careful testing.

**1. The decomposition fails its own null test.** Run the fingerprint on
`w_star` itself, where TAC is exactly 1.0 and nothing is misspecified. Every
dimension should be non-negative. Across the six configurations (three pools,
raw and standardized):

| configuration | TAC(w*) | dimensions with F_k < 0 at w* |
|---------------|--------:|-------------------------------|
| standardized, pool 1 | 1.0000 | `main_eng` -0.009 |
| standardized, pool 2 | 1.0000 | none (`main_eng` +0.006 is still the minimum) |
| standardized, pool 3 | 1.0000 | `main_eng` -0.015 |
| raw, pool 1 | 1.0000 | `d_speed` -0.052, `d_tilt` -0.010, `crash` -0.101 |
| raw, pool 2 | 1.0000 | `d_speed` -0.019, `d_tilt` -0.017, `crash` -0.064 |
| raw, pool 3 | 1.0000 | `d_speed` -0.029, `d_tilt` -0.030, `crash` -0.109 |

Five of six configurations flag a sign error in a reward that has none. On raw
pool 1, `crash` at -0.101 is the same number the write-up presents as the
fingerprint correctly handling the univariate crash confound. It is the null
test failing, not a correction of the baseline.

The negatives come from low-order coalitions. A Shapley value averages a
dimension's marginal contribution over every coalition, including the one where
it enters alone. `crash` alone, with its correct weight of -5, disagrees with the
labels (about -0.19 under the tau-a form of the score), because crashing
trajectories fire the engines less and the raw labels mostly reward low engine
use. Refitting the weights inside each coalition removes every negative, and
leave-one-out, which only scores a dimension with all others present, raises no
false alarm on `w_star` on any pool. A negative `F_k` says the term points the
wrong way when evaluated without the features it is correlated with. It does not
say `w_k` has the wrong sign.

**2. The sign-flip result survives, but it is not evidence of a diagnostic.**
Flipping one dimension and leaving the other seven exact is not how a
hand-designed reward is wrong, but that is not the problem: with every weight
jittered by 15% or 30% and one dimension sign-flipped, the argmin rule still
scores 8/8 on all three standardized pools and 5/8 on all three raw pools. It
still does not show a useful diagnostic:

- Leave-one-out (drop one term, rescore) localizes the flipped dimension 8/8 on
  every pool, raw and standardized, with no false alarms on `w_star`. The
  Shapley rule gets 5/8 on raw features and 2/8 on a second LunarLander pool of
  480 trajectories. (Tau-a form of the score, which gives the same Shapley
  localization as tau-b where both were run.)
- Because the rule fires on correctly specified dimensions, a negative value on
  a real reward cannot be told apart from a sign error without already knowing
  `w_star`.
- The `main_eng` row in the table above is the diagnostic returning its default:
  `main_eng` is already the minimum at the uncorrupted `w_star` on all three
  standardized pools (-0.009, +0.006, -0.015).
- It is blind to magnitude errors by construction. A singleton coalition's value
  depends only on the sign of its weight, since sign(c x) = sign(x) for c > 0.
  On a small three-dimensional synthetic check, magnitude corruptions were
  localized in 0 of 8 seeds. That check was not repeated on LunarLander, but
  the mechanism does not depend on the data.

**3. The structural problems are real but are not the cause.** Setting
`v({}) = 0` is a convention, but moving `v({})` by Delta shifts every `F_k` by
exactly -Delta/d, so no ordering or argmin changes. Tau-b's coalition-dependent
normalizer inflates small coalitions (about 1.27x for single dimensions, gone by
four), but switching to tau-a leaves the negatives in place. Separately, 50-64%
of each dimension's per-pair contributions cancel inside its single signed value.

**4. The identifiability boundary is weaker than stated.** The crossings in
`boundary.py` reproduce (about 0.22, 0.41, 0.60, 0.69 for w_B 0.5, 1, 2, 4; the
0.5 curve is within seed noise of zero, so that crossing is not reliable). But
`F_B` is the statistic whose sign the null test shows cannot be trusted, so its
zero crossing marks where one heuristic stops firing, not a limit on what the
preferences can identify. The claim that past it no diagnostic could separate
the spurious reward was argued, not shown: in the gridworld the spurious reward
scores TAC 0.82-0.90 against 1.0 for `w_star`, so the preferences do register
that it is wrong. What survives is qualitative: the attribution to a spurious
term drifts from negative to positive as correlation grows, without any alarm.

### What I tried next, and why it is not a fix

A swap-to-reference game: set the weights outside `S` to a reference `w_star`
instead of zero, so the empty coalition scores `TAC(w_star)` and the total is
the deficit `TAC(w) - TAC(w_star)`. Cleaner, but not a working method:

- With the exact `w_star` it localized 91% of cases on the real feature
  geometry, but with the exact `w_star` known, a coordinate-wise comparison finds
  the corrupted dimension directly (the corruptions, x-2 or x6, dwarf the 15-30%
  jitter).
- With a fitted reference, the only kind a practitioner has, it fell to 24/32
  (75%) even at reference TAC 0.99, and to 17/32 (53%) with a weaker one. Below
  a reference TAC of about 0.77 the deficit changes sign.
- None of it was run on human preferences; the human LunarLander preferences it
  was meant for are not public.

### What still stands

- The feature-scale observation: raw engine features are summed step counts with
  standard deviations two to three orders of magnitude above the rest, so the
  raw labeler is dominated by engine terms and standardization matters. The 0.82
  attribution share is not a reliable measure of it (0.60 with per-coalition
  refit, about 0.54 once cancellation is separated out, 0.95 on a larger pool).
- The failure of the univariate-gap heuristic for omissions.
- Label-noise robustness is a (1 - 2p) property of any rank-based method.
- Greedy search beats the fingerprint as a repair policy on this benchmark.
- Blindness to omitted terms, though close to trivial: an omitted weight gets
  exactly zero, which says no more than reading the weight vector.

Downgraded: Soft-TAC fits at TAC around 0.99 sit at cosine 0.70-0.96 from
`w_star` across standardized pools. That is one seed per pool, and expected,
since preferences only constrain a linear reward to a cone of directions.

## Contents

- `fingerprint.py` implements TAC, the univariate baseline, and the exact
  Shapley fingerprint, and runs the LunarLander experiments: the anatomy
  of the preference labels, sign-flip localization, and the omission
  negative result, on raw and standardized features.
- `gridworld.py` implements a 9x9 gridworld in which feature correlation
  is a controlled variable, plus a synthetic covariance sweep. It runs
  the correlation curves behind the identifiability-boundary result: how
  univariate screening starts crediting an irrelevant feature as
  correlation grows, and where a spurious reward term stops being
  detectable from preferences.
- `boundary.py` sweeps the spurious weight on the synthetic pools and
  prints the zero crossing of F_B for each weight: the identifiability
  boundary behind the right panel of the figure above.
- `experiments.py` reproduces the label-noise and preference-budget
  sweeps and the repair loop across pools (the appendix tables); pass one
  or more pools with `--data`.
- `repair_loop.py` is the iterative sign-flip repair (flip the most
  negative dimension, recompute, repeat) that `experiments.py` uses.
- `generate_data.py` regenerates a trajectory pool by training a DQN and
  rolling out checkpoints (requires `gymnasium` and `stable-baselines3`).
- `figures/confound_figure.py` and `figures/curves_figure.py` regenerate
  the two figures into `assets/`.
- `trajectories.npz` holds 75 LunarLander trajectories as 8-dimensional
  feature sums, generated by rolling out DQN checkpoints of varying
  skill so the pool contains crashes, timeouts, and landings.
- `data/` holds the two independently regenerated pools used to check
  that the results reproduce beyond the original pool.

## Run

```
pip install -r requirements.txt
python fingerprint.py
python gridworld.py
python boundary.py
python experiments.py --data trajectories.npz data/trajectories_regen1.npz data/trajectories_regen2.npz
python figures/confound_figure.py
python figures/curves_figure.py
```

The experiment scripts print their tables to stdout; `fingerprint.py
--data PATH` runs the same experiments on a different trajectory pool,
and `experiments.py` takes one or more pools with `--data`. The figure
scripts write into `assets/`.

## License

MIT
