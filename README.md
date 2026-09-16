# TAC Fingerprints

Per-dimension decomposition of the Trajectory Alignment Coefficient (TAC)
for linear reward functions.

> **Correction, September 2026 — the central claim does not hold.**
> This repository decomposes TAC across a linear reward's dimensions with an
> exact Shapley attribution, and reads a negative value as a sign error in that
> dimension. That reading is wrong, and the headline 8-of-8 localization result
> below is an artifact of the corruption protocol. The code runs and the numbers
> reproduce; what changed is what they mean. See **[What is wrong](#what-is-wrong)**.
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

Note the `main_eng` row. `main_eng` is already the most negative dimension at
the uncorrupted `w_star` itself (-0.0087, +0.0056, -0.0150 across the three
standardized pools), so that row is the diagnostic returning its default
answer, not detecting the flip.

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

Four problems, in descending severity. All four are checkable from files already
in this repository, or from the scripts here run under a different protocol.

**1. The decomposition fails its own null test.** Run the fingerprint on
`w_star` itself, where TAC is exactly 1.0 and nothing is misspecified. Every
dimension should be non-negative. Recomputing the Shapley values from the
saved coalition tables:

| configuration | TAC(w*) | dimensions with F_k < 0 at w* |
|---------------|--------:|-------------------------------|
| standardized, pool 1 | 1.0000 | `main_eng` -0.0087 |
| standardized, pool 3 | 1.0000 | `main_eng` -0.0150 |
| raw features         | 1.0000 | `d_speed` -0.0525, `d_tilt` -0.0096, `crash` -0.1006 |

Three of four configurations flag a sign error in a reward that has none. The
raw-feature row is the sharper one: `crash` at -0.1006 is the same number the
write-up presents as the fingerprint correctly catching the univariate crash
confound. It is not a correction of the baseline; it is the null test failing.

The conceptual error is a conflation. `F_k` measures how much the term
`w_k * f_k` changes agreement when added to a coalition. It does not measure
whether `w_k` has the right sign. A negative `F_k` says the term lowers
agreement in context, which a correctly specified dimension can do whenever it
trades off against others. Calling that misspecification requires already
knowing the right weight, which is what the diagnostic was supposed to tell you.

**2. The localization protocol hands over the answer.** The 8-of-8 result flips
one dimension of `w_star` and leaves the other seven exactly correct, which is
not how a hand-designed reward is wrong. Perturbing every dimension by 15-30%
with one corrupted more severely, at eight dimensions on the real feature
matrix, this attribution lands at **19-28%** — near chance for eight
dimensions. Dimensionality is not the cause: the same protocol with synthetic
independent features and an exact reference scores 100%, and real feature
correlation costs about nine points. The loss is in the reference.

**3. It is blind to magnitude errors.** A removal game asks whether a feature is
useful, not whether its weight is the right size. On a seed sweep where the
corruption is a magnitude error rather than a sign flip, it scores **0 of 8**.
This is the more likely failure in practice, since the eight components'
magnitudes vary considerably.

**4. Two structural problems with the game.** The empty coalition zeroes every
weight, so every pair ties and Kendall's tau-b is 0/0; setting `v({}) = 0` is a
convention, which makes the efficiency property a split of a bounded scalar by
fiat rather than a measurement. Separately, tau-b's normalizer counts pairs left
untied by the reward, and zeroing weights manufactures ties, so the denominator
changes with every coalition and each marginal contribution mixes a real change
in agreement with a rescaling artifact.

### What replaces it

Stop removing dimensions and start swapping them: set the weights outside `S` to
a reference `w_star` instead of to zero. The empty coalition is then
`TAC(w_star)` rather than a tie, no ties are manufactured, and the quantity
being divided is the alignment deficit `TAC(w) - TAC(w_star)`, which means
something the naive total does not.

That method is better, and its first results were overstated for the same
reason. A single-coordinate corruption makes every other dimension a literal
null player, so the attribution is exactly
`(0, ..., TAC(w) - TAC(w_star), ..., 0)` with a perfect margin on any dataset —
an algebraic identity, not a detection result. Under the all-dimensions
protocol it localizes correctly about 75-90% of the time with a good reference,
and accuracy is governed almost entirely by reference quality rather than by
dimensionality, feature correlation, or label noise. Below roughly
`TAC(w_star) = 0.77` the deficit inverts sign and the decomposition explains a
deficit that does not exist, so held-out `TAC(w_star)` has to be reported as a
gate before any attribution is read.

### What still stands

The feature-scale finding (on raw features the two engine dimensions absorb 0.82
of the attribution mass while the scalar TAC reads 1.0), the identifiability
boundary under correlation and its dependence on the magnitude of the spurious
term, the structural blindness to omitted terms, the failure of the
univariate-gap heuristic, and that greedy search beats the fingerprint as a
repair policy on this benchmark. None of these depend on the decision rule.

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
