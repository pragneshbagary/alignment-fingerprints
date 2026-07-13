import numpy as np

from fingerprint import (label, pair_diffs, shapley_fingerprint, tac,
                         univariate_fingerprint)

GRID_FEATURES = ["step", "item_a", "item_b", "hazard", "goal"]

W_STAR_GRID = np.array([-0.2, 2.0, 0.0, -3.0, 5.0], dtype=np.float64)
W_SPURIOUS = np.array([-0.2, 2.0, 2.0, -3.0, 5.0], dtype=np.float64)

SIZE = 9
START = (0, 4)
GOAL = (8, 4)

STEP_CAP = 35

MIX_LEVELS = [0.0, 0.17, 0.33, 0.5, 0.67, 1.0]
N_EPISODES = 80
N_ITEMS = 6
N_HAZARDS = 5
SEED = 7


def build_layout(m, rng):
    """Place items and hazards. m = fraction of B items co-located with A.

    A items live in the top region (y <= 3), stand-alone B items in the
    bottom region (y >= 5), hazards in the middle band the direct route
    crosses.
    """
    xs = rng.choice(np.arange(1, SIZE - 1), size=N_ITEMS, replace=False)
    a_tiles = [(int(x), int(rng.integers(0, 4))) for x in xs]

    n_coloc = int(round(m * N_ITEMS))
    b_tiles = list(a_tiles[:n_coloc])
    xs_b = rng.choice(np.arange(1, SIZE - 1), size=N_ITEMS - n_coloc,
                      replace=False)
    b_tiles += [(int(x), int(rng.integers(5, SIZE))) for x in xs_b]

    used = set(a_tiles) | set(b_tiles) | {START, GOAL}
    hazards = set()
    while len(hazards) < N_HAZARDS:
        t = (int(rng.integers(2, SIZE - 2)), 4)
        if t not in used:
            hazards.add(t)
    return {"a": a_tiles, "b": b_tiles, "hazard": hazards}


def step_toward(pos, target, rng, eps):
    x, y = pos
    if rng.random() < eps:
        dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)]
    else:
        dx = np.sign(target[0] - x)
        dy = np.sign(target[1] - y)
        if abs(target[0] - x) >= abs(target[1] - y):
            dy = 0
        else:
            dx = 0
    return (int(np.clip(x + dx, 0, SIZE - 1)),
            int(np.clip(y + dy, 0, SIZE - 1)))


def walk(layout, rng):
    n_way = int(rng.integers(0, 4))
    beta = rng.uniform()
    eps = float(rng.choice([0.0, 0.1, 0.2, 0.5, 0.6]))

    waypoints = []
    for _ in range(n_way):
        pool = layout["a"] if rng.random() < beta else layout["b"]
        waypoints.append(pool[rng.integers(len(pool))])
    waypoints.sort(key=lambda t: t[0])    # keep the route short
    targets = waypoints + [GOAL]

    a_left = set(layout["a"])
    b_left = set(layout["b"])
    phi = np.zeros(5, dtype=np.float64)
    pos = START
    for target in targets:
        while pos != target:
            if phi[0] >= STEP_CAP:
                return phi
            pos = step_toward(pos, target, rng, eps)
            phi[0] += 1
            if pos in a_left:
                a_left.discard(pos)
                phi[1] += 1
            if pos in b_left:
                b_left.discard(pos)
                phi[2] += 1
            if pos in layout["hazard"]:
                phi[3] += 1
            if pos == GOAL:
                phi[4] = 1
                return phi
    return phi


def generate_pool(m, seed):
    rng = np.random.default_rng([seed, int(m * 100)])
    layout = build_layout(m, rng)
    return np.stack([walk(layout, rng) for _ in range(N_EPISODES)])

def localization_rate(w_star, dPhi, y):
    dims = [k for k in range(len(w_star)) if w_star[k] != 0]
    hits = 0
    for k in dims:
        w_pert = w_star.copy()
        w_pert[k] *= -1
        shap, _ = shapley_fingerprint(w_pert, dPhi, y)
        hits += int(np.argmin(shap)) == k
    return hits, len(dims)


def analyze_pool(Phi, w_star, w_spur, a_idx, b_idx):
    dPhi = pair_diffs(Phi)
    y = label(dPhi, w_star)
    corr_ab = float(np.corrcoef(Phi[:, a_idx], Phi[:, b_idx])[0, 1])
    uni = univariate_fingerprint(dPhi, y)
    shap_spur, tac_spur = shapley_fingerprint(w_spur, dPhi, y)
    hits, total = localization_rate(w_star, dPhi, y)
    return {
        "corr_ab": corr_ab,
        "uni_b": uni[b_idx],
        "tac_spur": tac_spur,
        "shap_b_spur": shap_spur[b_idx],
        "loc": f"{hits}/{total}",
        "dPhi": dPhi,
        "y": y,
    }


def print_curve_header(knob):
    print(f"{knob:>6} | {'corr(A,B)':>9} | {'uni tau B':>9} | "
          f"{'TAC spur':>8} | {'shap B spur':>11} | {'flip loc':>8}")
    print("-" * 66)


def print_curve_row(knob_val, r):
    print(f"{knob_val:>6} | {r['corr_ab']:>9.2f} | {r['uni_b']:>9.3f} | "
          f"{r['tac_spur']:>8.3f} | {r['shap_b_spur']:>11.3f} | "
          f"{r['loc']:>8}")


def run_gridworld():
    print("=" * 78)
    print("gridworld: correlation knob via co-location fraction m")
    print("=" * 78)
    print(f"\n{N_EPISODES} episodes per pool, w_star_grid = "
          f"{W_STAR_GRID.tolist()} over {GRID_FEATURES}")
    print("item B is worthless to the human (weight 0); the spurious reward")
    print("gives it weight +2. columns: univariate credit to worthless B,")
    print("scalar TAC of the spurious reward (how invisible the")
    print("misspecification is), B's shapley value under the spurious reward")
    print("(negative = fingerprint flags it as hurting alignment), and")
    print("sign-flip localization rate over the 4 nonzero dims\n")

    print_curve_header("m")
    results = {}
    for m in MIX_LEVELS:
        Phi = generate_pool(m, SEED)
        r = analyze_pool(Phi, W_STAR_GRID, W_SPURIOUS, a_idx=1, b_idx=2)
        results[m] = r
        print_curve_row(f"{m:.2f}", r)

    m_hi = MIX_LEVELS[-1]
    r = results[m_hi]
    uni = univariate_fingerprint(r["dPhi"], r["y"])
    shap_star, tac_star = shapley_fingerprint(W_STAR_GRID, r["dPhi"], r["y"])
    print(f"\nfull fingerprint at m={m_hi:.2f} "
          f"(corr(A,B)={r['corr_ab']:.2f}):\n")
    print(f"{'':>16}" + "".join(f"{n:>9}" for n in GRID_FEATURES))
    print("-" * 62)
    print(f"{'univariate tau':>16}" + "".join(f"{v:>9.3f}" for v in uni))
    print(f"{'shapley w_star':>16}" + "".join(f"{v:>9.3f}" for v in shap_star))
    print(f"\nscalar TAC(w_star_grid) = {tac_star:.4f}   "
          f"shapley sum = {shap_star.sum():.4f} (additivity check)")
    print("(univariate credits worthless B; shapley of the true reward")
    print("gives B exactly 0)\n")

SYN_DIMS = ["dim_a", "dim_b", "dim_c", "dim_d", "dim_e"]
W_STAR_SYN = np.array([2.0, 0.0, -1.0, 1.0, -0.5], dtype=np.float64)
W_SPUR_SYN = np.array([2.0, 2.0, -1.0, 1.0, -0.5], dtype=np.float64)
SYN_N = 200
SYN_RHOS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]


def synthetic_pool(rho, rng):
    a = rng.normal(size=SYN_N)
    b = rho * a + np.sqrt(1 - rho ** 2) * rng.normal(size=SYN_N)
    rest = rng.normal(size=(SYN_N, 3))
    return np.column_stack([a, b, rest])


def run_synthetic():
    print("=" * 78)
    print("synthetic sweep: Phi ~ N(0, Sigma), corr(dim_a, dim_b) = rho")
    print("=" * 78)
    print(f"\n{SYN_N} samples per rho, w_star_syn = {W_STAR_SYN.tolist()} "
          f"over {SYN_DIMS}")
    print("dim_b is worthless (weight 0), spurious reward gives it +2\n")

    print_curve_header("rho")
    for rho in SYN_RHOS:
        rng = np.random.default_rng([SEED, int(rho * 100)])
        Phi = synthetic_pool(rho, rng)
        r = analyze_pool(Phi, W_STAR_SYN, W_SPUR_SYN, a_idx=0, b_idx=1)
        print_curve_row(f"{rho:.2f}", r)
    print()


if __name__ == "__main__":
    run_gridworld()
    run_synthetic()
