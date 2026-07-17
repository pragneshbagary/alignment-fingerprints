import numpy as np

from fingerprint import label, pair_diffs, shapley_fingerprint
from gridworld import W_STAR_SYN, synthetic_pool

W_B_LEVELS = [0.5, 1.0, 2.0, 4.0]
RHOS = [round(0.05 * k, 2) for k in range(20)] + [0.99]
SEEDS = [7, 8, 9, 10, 11]

B_IDX = 1


def f_b_over_seeds(w_b, rho):
    w_spur = W_STAR_SYN.copy()
    w_spur[B_IDX] = w_b
    vals = []
    for seed in SEEDS:
        rng = np.random.default_rng([seed, int(rho * 100)])
        Phi = synthetic_pool(rho, rng)
        dPhi = pair_diffs(Phi)
        y = label(dPhi, W_STAR_SYN)
        shap, _ = shapley_fingerprint(w_spur, dPhi, y)
        vals.append(shap[B_IDX])
    return float(np.mean(vals)), float(np.std(vals))


def zero_crossing(rhos, means):
    for i in range(len(means) - 1):
        if means[i] < 0 <= means[i + 1]:
            r0, r1 = rhos[i], rhos[i + 1]
            v0, v1 = means[i], means[i + 1]
            return r0 + (r1 - r0) * (-v0) / (v1 - v0)
    return None


def run_boundary():
    print("=" * 78)
    print("identifiability boundary: spurious-weight sweep on synthetic pools")
    print("=" * 78)
    print(f"\nsame pool generator as gridworld.py's synthetic sweep, "
          f"seeds {SEEDS}")
    print("dim_b is worthless to the human; the spurious reward gives it")
    print("weight w_B. F_B is dim_b's shapley value under that reward,")
    print("mean over seeds (std in parentheses). the zero crossing of the")
    print("mean is the correlation above which the spurious term stops")
    print("being detectable from the preferences\n")

    print(f"{'rho':>6} |" + "".join(f"{f'w_B={w:g}':>16}" for w in W_B_LEVELS))
    print("-" * 71)
    curves = {w: [] for w in W_B_LEVELS}
    for rho in RHOS:
        cells = []
        for w in W_B_LEVELS:
            mean, std = f_b_over_seeds(w, rho)
            curves[w].append(mean)
            cells.append(f"{mean:+.3f} ({std:.3f})")
        print(f"{rho:>6.2f} |" + "".join(f"{c:>16}" for c in cells))

    print("\nzero crossing of mean F_B (the identifiability boundary):")
    for w in W_B_LEVELS:
        c = zero_crossing(RHOS, curves[w])
        where = f"rho ~ {c:.2f}" if c is not None else "none in range"
        print(f"  w_B={w:g}: {where}")
    print()


if __name__ == "__main__":
    run_boundary()
