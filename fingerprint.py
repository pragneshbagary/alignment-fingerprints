import math

import numpy as np
import torch

FEATURE_NAMES = ["progress", "d_speed", "d_tilt", "d_legs",
                 "side_eng", "main_eng", "crash", "safe_land"]

W_STAR = np.array([-2.0, -0.5, -1.0, 1.0, -0.1, -0.1, -5.0, 5.0],
                  dtype=np.float64)

def load_phi(path="trajectories.npz", scale=False):
    Phi = np.load(path)["Phi"].astype(np.float64)
    if scale:
        Phi = Phi / Phi.std(axis=0) 
    return Phi


def pair_diffs(Phi):
    """All trajectory pairs (i < j), returned as Phi_i - Phi_j."""
    iu, ju = np.triu_indices(len(Phi), k=1)
    return Phi[iu] - Phi[ju]


def label(dPhi, w_star):
    """Preference labels in {-1, 0, +1}, same rule as label_pairs()."""
    return np.sign(dPhi @ w_star)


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

def univariate_fingerprint(dPhi, y):
    """ tau-b of each feature alone against the human preferences.
    returns an 8-vector of tau-b values, one per feature.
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


def softtac_loss(w, dPhi, y, alpha):
    return 1 - torch.mean(y * torch.tanh(alpha * (dPhi @ w)))


def train_soft_tac(dPhi, y, seed=42, alpha=1.0, epochs=500, lr=0.05):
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

    print("part 1: fingerprint of w_star against its own labels")
    print("(scalar TAC is 1.0 by construction here; which dimensions actually")
    print("carry the ranking?)\n")
    uni = univariate_fingerprint(dPhi, y)
    shap_star, tac_star = shapley_fingerprint(W_STAR, dPhi, y)
    print_fingerprint_table(
        [("univariate tau", uni), ("shapley", shap_star)], "")
    print(f"scalar TAC(w_star) = {tac_star:.4f}   "
          f"shapley sum = {shap_star.sum():.4f} (additivity check)")
    top = np.argsort(-np.abs(shap_star))[:3]
    print("largest shapley contributions: "
          + ", ".join(f"{FEATURE_NAMES[i]} {shap_star[i]:+.3f}" for i in top)
          + "\n")

    print("part 2: Soft-TAC learned reward (seed 42)")
    print("(how well does training recover w_star, and does the learned")
    print("fingerprint match?)\n")
    w_learned = train_soft_tac(dPhi, y)
    shap_l, tac_l = shapley_fingerprint(w_learned, dPhi, y)
    rec = recovery(w_learned, W_STAR)
    print(f"recovery (cosine to w_star) = {rec:.4f}   "
          f"scalar TAC = {tac_l:.4f}\n")
    print_fingerprint_table(
        [("shapley w_star", shap_star),
         ("shapley learned", shap_l),
         ("difference", shap_l - shap_star)], "")
    gap = shap_l - shap_star
    worst = int(np.argmax(np.abs(gap)))
    print(f"largest fingerprint gap: {FEATURE_NAMES[worst]} "
          f"({gap[worst]:+.3f})\n")

    print("part 3: localization test, one dimension of w_star sign-flipped")
    print("(scalar TAC should drop, but can the shapley argmin also point at")
    print("WHICH dimension was flipped?)\n")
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
    print(f"\nlocalized {hits}/8 sign flips")
    if hits == 8:
        print("scalar TAC only flagged that something was wrong; the shapley")
        print("argmin identified what, in every case")
    print()

    print("part 4: omission test, one dimension of w_star zeroed")
    print("(same question for a missing dimension. flagging rule: argmax of")
    print("|univariate| - |shapley|, i.e. a dimension that predicts the")
    print("human's preferences but contributes little to the reward's")
    print("agreement)\n")
    flagged = []
    hits_om = 0
    own_shap = []
    print(f"{'zeroed':>10} | {'scalar TAC':>10} | {'shap[zeroed]':>12} | "
          f"{'flagged':>10} | {'score':>6} | correct")
    print("-" * 71)
    for k in range(8):
        w_pert = W_STAR.copy()
        w_pert[k] = 0.0
        shap_p, tac_p = shapley_fingerprint(w_pert, dPhi, y)
        own_shap.append(abs(shap_p[k]))
        score = np.abs(uni) - np.abs(shap_p)
        guess = int(np.argmax(score))
        flagged.append(guess)
        hits_om += guess == k
        print(f"{FEATURE_NAMES[k]:>10} | {tac_p:>10.3f} | "
              f"{shap_p[k]:>12.3f} | {FEATURE_NAMES[guess]:>10} | "
              f"{score[guess]:>6.3f} | {'yes' if guess == k else 'NO'}")
    counts = {}
    for g in flagged:
        counts[g] = counts.get(g, 0) + 1
    dist = ", ".join(f"{FEATURE_NAMES[g]} x{c}"
                     for g, c in sorted(counts.items(), key=lambda t: -t[1]))
    print(f"\nlocalized {hits_om}/8 omissions   "
          f"flagged-dim distribution: {dist}")
    if max(own_shap) < 1e-12:
        print("the zeroed dimension's own shapley value came out 0 in every")
        print("run: a zero-weight dimension never changes any coalition, so")
        print("the fingerprint itself is blind to omissions")
    if max(counts.values()) >= 5:
        print("and the flagging heuristic degenerates to a near-constant flag")
        print("rather than localizing; any hits above are that default landing")
        print("on the right answer. omission detection remains unsolved")
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Per-dimension alignment fingerprint experiments.")
    parser.add_argument("--data", default="trajectories.npz",
                        help="trajectory dataset (npz with a Phi array)")
    args = parser.parse_args()

    run_experiments(scale=False, data=args.data)
    run_experiments(scale=True, data=args.data)
