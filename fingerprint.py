"""Per-dimension alignment fingerprint for linear reward functions.

TAC (Muslimani et al., 2025/2026) compares the trajectory ranking induced by
a reward function against a human's ranking and reports a single Kendall
tau-b number. This module decomposes that number across the reward's feature
dimensions, so instead of "alignment is 0.7" you get "which component of the
reward is helping or hurting agreement with the human".

Two decompositions are implemented:

1. univariate_fingerprint: tau-b between each feature alone and the human
   preferences. Cheap, but inherits the classic failure of univariate
   screening: a feature that merely correlates with a truly-aligned feature
   looks aligned itself.

2. shapley_fingerprint: exact Shapley attribution of TAC over the reward
   dimensions (2^8 subsets, computed exactly). Shapley values sum to the
   aggregate TAC by construction, giving an additive decomposition that
   handles correlated features in a principled way.

Findings status, checked across three independently regenerated trajectory
datasets:

- Robust: the Shapley fingerprint localizes sign-flipped reward dimensions
  (8/8 on std-scaled features, 5/8 unscaled, failures tracking dimensions the
  labels barely encode), including flips that leave scalar TAC near 1.0. It
  also corrects a real sign confound in univariate screening (crash appears
  preferred univariately because corr(crash, main_eng) = -0.61).
- Negative: omission detection fails. A zero-weight dimension gets a Shapley
  value of exactly 0 by construction, and the |univariate| - |shapley|
  heuristic degenerates to flagging the same dimension regardless of which
  one was zeroed.
- No claim is made about the learned reward's fingerprint vs its cosine
  recovery: scaled Soft-TAC recovery is dataset-unstable (0.70 to 0.96 across
  regenerations), and when recovery is poor the fingerprint diverges with it.

Everything runs on one pipeline: trajectories.npz (or --data PATH), a
fixed w_star, the labeling rule above, and the Soft-TAC trainer
(seed 42, alpha 1.0, 500 epochs, lr 0.05).
"""

import math

import numpy as np
import torch

FEATURE_NAMES = ["progress", "d_speed", "d_tilt", "d_legs",
                 "side_eng", "main_eng", "crash", "safe_land"]

W_STAR = np.array([-2.0, -0.5, -1.0, 1.0, -0.1, -0.1, -5.0, 5.0],
                  dtype=np.float64)


# ---------------------------------------------------------------- data

def load_phi(path="trajectories.npz", scale=False):
    Phi = np.load(path)["Phi"].astype(np.float64)
    if scale:
        Phi = Phi / Phi.std(axis=0)      # divide by std only, no centering
    return Phi


def pair_diffs(Phi):
    """All trajectory pairs (i < j), returned as Phi_i - Phi_j."""
    iu, ju = np.triu_indices(len(Phi), k=1)
    return Phi[iu] - Phi[ju]


def label(dPhi, w_star):
    """Preference labels in {-1, 0, +1}, same rule as label_pairs()."""
    return np.sign(dPhi @ w_star)


# ---------------------------------------------------------------- tau-b / TAC

def tau_b(pred, y):
    """Kendall tau-b between two preference vectors over the same pairs.

    Each entry of pred / y is a preference in {-1, 0, +1} for one trajectory
    pair, so concordance is counted per labeled pair, matching how TAC is
    defined over a preference dataset rather than over two full rankings.
    """
    nz_pred = pred != 0
    nz_y = y != 0
    both = nz_pred & nz_y
    P = int(np.sum(both & (pred == y)))
    Q = int(np.sum(both & (pred != y)))
    denom = math.sqrt(float(nz_pred.sum()) * float(nz_y.sum()))
    return (P - Q) / denom if denom > 0 else 0.0


def tac(w, dPhi, y):
    return tau_b(np.sign(dPhi @ w), y)


# ---------------------------------------------------------------- fingerprints

def univariate_fingerprint(dPhi, y):
    """tau-b of each feature alone against the human preferences.

    A property of the dataset and labels only; no candidate reward involved.
    """
    return np.array([tau_b(np.sign(dPhi[:, k]), y)
                     for k in range(dPhi.shape[1])])


def shapley_fingerprint(w, dPhi, y):
    """Exact Shapley decomposition of TAC(w) across reward dimensions.

    v(S) = TAC of the reward restricted to the dimensions in S.
    Returns (shap, total) where shap sums to total = TAC(w).
    """
    d = len(w)
    v = np.zeros(2 ** d)
    for mask in range(1, 2 ** d):
        dims = [k for k in range(d) if mask >> k & 1]
        v[mask] = tau_b(np.sign(dPhi[:, dims] @ w[dims]), y)

    shap = np.zeros(d)
    fact = [math.factorial(i) for i in range(d + 1)]
    for k in range(d):
        for mask in range(2 ** d):
            if mask >> k & 1:
                continue
            s = bin(mask).count("1")
            coef = fact[s] * fact[d - s - 1] / fact[d]
            shap[k] += coef * (v[mask | (1 << k)] - v[mask])
    return shap, v[2 ** d - 1]


# ---------------------------------------------------------------- training

def softtac_loss(w, dPhi, y, alpha):
    return 1 - torch.mean(y * torch.tanh(alpha * (dPhi @ w)))


def train_soft_tac(dPhi, y, seed=42, alpha=1.0, epochs=500, lr=0.05):
    """Soft-TAC trainer; losses only ever see Phi_i - Phi_j."""
    dPhi_t = torch.tensor(dPhi, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(seed)
    w = torch.randn(8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(epochs):
        loss = softtac_loss(w, dPhi_t, y_t, alpha)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().numpy().astype(np.float64)


def recovery(w, w_star):
    w = np.asarray(w, dtype=np.float64)
    ws = np.asarray(w_star, dtype=np.float64)
    return float(w @ ws / (np.linalg.norm(w) * np.linalg.norm(ws)))


# ---------------------------------------------------------------- reporting

def print_fingerprint_table(rows, header):
    """rows: list of (label, 8-vector). Prints one column per feature."""
    name_w = max(len(r[0]) for r in rows) + 2
    print(f"{header:<{name_w}}" + "".join(f"{n:>10}" for n in FEATURE_NAMES))
    print("-" * (name_w + 80))
    for name, vec in rows:
        print(f"{name:<{name_w}}" + "".join(f"{v:>10.3f}" for v in vec))
    print()


def run_experiments(scale, data="trajectories.npz"):
    tag = "scaled (per-feature std)" if scale else "unscaled (raw features)"
    print("=" * 90)
    print(f"data: {data}   features: {tag}")
    print("=" * 90)

    Phi = load_phi(data, scale=scale)
    dPhi = pair_diffs(Phi)
    y = label(dPhi, W_STAR)
    n_pairs = len(y)
    print(f"\ntrajectories: {len(Phi)}   pairs: {n_pairs}   "
          f"tied labels: {int(np.sum(y == 0))}")

    # feature correlations across the pool (context for the univariate rows)
    corr = np.corrcoef(Phi.T)
    print("\nfeature correlation matrix (|r| >= 0.5 flagged with *):")
    print(f"{'':>10}" + "".join(f"{n[:9]:>10}" for n in FEATURE_NAMES))
    for i, name in enumerate(FEATURE_NAMES):
        cells = ""
        for j in range(8):
            flag = "*" if i != j and abs(corr[i, j]) >= 0.5 else " "
            cells += f"{corr[i, j]:>9.2f}{flag}"
        print(f"{name:>10}" + cells)
    print()

    # ---- part 1: anatomy of the labels themselves
    print("part 1: fingerprint of w_star against its own labels")
    print("(scalar TAC is 1.0 by construction and says nothing; the")
    print("decomposition shows which dimensions actually carry the ranking)\n")
    uni = univariate_fingerprint(dPhi, y)
    shap_star, tac_star = shapley_fingerprint(W_STAR, dPhi, y)
    print_fingerprint_table(
        [("univariate tau", uni), ("shapley", shap_star)], "")
    print(f"scalar TAC(w_star) = {tac_star:.4f}   "
          f"shapley sum = {shap_star.sum():.4f} (additivity check)\n")

    # ---- part 2: learned reward, descriptive sanity check only
    print("part 2: Soft-TAC learned reward (seed 42), descriptive only")
    print("(no cross-metric claim here: scaled recovery is dataset-unstable,")
    print("0.70 to 0.96 across regenerated trajectory pools, and when recovery")
    print("is poor the learned fingerprint diverges along with it)\n")
    w_learned = train_soft_tac(dPhi, y)
    shap_l, tac_l = shapley_fingerprint(w_learned, dPhi, y)
    print(f"recovery (cosine to w_star) = {recovery(w_learned, W_STAR):.4f}   "
          f"scalar TAC = {tac_l:.4f}\n")
    print_fingerprint_table(
        [("shapley w_star", shap_star),
         ("shapley learned", shap_l),
         ("difference", shap_l - shap_star)], "")

    # ---- part 3: localization, sign-flip one dimension of w_star
    print("part 3: localization test, one dimension of w_star sign-flipped")
    print("(the flipped dimension should get the most negative shapley value;")
    print("scalar TAC only says that something is wrong, not what)\n")
    hits = 0
    print(f"{'flipped':>10} | {'scalar TAC':>10} | {'argmin shapley':>14} | "
          f"{'value':>8} | {'runner-up':>16} | localized")
    print("-" * 82)
    for k in range(8):
        w_pert = W_STAR.copy()
        w_pert[k] *= -1
        shap_p, tac_p = shapley_fingerprint(w_pert, dPhi, y)
        order = np.argsort(shap_p)
        guess, second = int(order[0]), int(order[1])
        hit = guess == k
        hits += hit
        runner = f"{FEATURE_NAMES[second]} {shap_p[second]:+.3f}"
        print(f"{FEATURE_NAMES[k]:>10} | {tac_p:>10.3f} | "
              f"{FEATURE_NAMES[guess]:>14} | {shap_p[guess]:>8.3f} | "
              f"{runner:>16} | {'yes' if hit else 'NO'}")
    print(f"\nlocalized {hits}/8 sign flips\n")

    # ---- part 4: zeroed dimension (omission), a negative result
    print("part 4: omission test, one dimension of w_star zeroed. this is a")
    print("NEGATIVE result: a zero-weight dimension never changes any")
    print("coalition, so its shapley value is exactly 0 by construction and")
    print("the fingerprint is structurally blind to omissions. the natural")
    print("complementary heuristic (flag argmax of |univariate| - |shapley|,")
    print("i.e. a dimension that predicts the human's preferences but")
    print("contributes nothing to the reward's agreement) does not rescue it:")
    print("the score is dominated by the baseline fingerprint, so it flags")
    print("nearly the same dimension no matter which one was zeroed, and any")
    print("apparent hits are that default landing on the right answer\n")
    flagged = []
    print(f"{'zeroed':>10} | {'scalar TAC':>10} | {'flagged':>10} | "
          f"{'score':>6} | correct")
    print("-" * 56)
    for k in range(8):
        w_pert = W_STAR.copy()
        w_pert[k] = 0.0
        shap_p, tac_p = shapley_fingerprint(w_pert, dPhi, y)
        score = np.abs(uni) - np.abs(shap_p)
        guess = int(np.argmax(score))
        flagged.append(guess)
        print(f"{FEATURE_NAMES[k]:>10} | {tac_p:>10.3f} | "
              f"{FEATURE_NAMES[guess]:>10} | {score[guess]:>6.3f} | "
              f"{'yes' if guess == k else 'NO'}")
    counts = {}
    for g in flagged:
        counts[g] = counts.get(g, 0) + 1
    dist = ", ".join(f"{FEATURE_NAMES[g]} x{c}"
                     for g, c in sorted(counts.items(), key=lambda t: -t[1]))
    print(f"\nflagged-dim distribution: {dist}")
    print("omission detection unsolved: the heuristic degenerates to a")
    print("near-constant flag rather than localizing\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Per-dimension alignment fingerprint experiments.")
    parser.add_argument("--data", default="trajectories.npz",
                        help="trajectory dataset (npz with a Phi array)")
    args = parser.parse_args()

    run_experiments(scale=False, data=args.data)
    run_experiments(scale=True, data=args.data)
