"""Solve the mistake-sim insertion/deletion rate caps for entropy parity.

Goal: choose (INSERTION_RATE_CAP, DELETION_RATE_CAP) so that the mistake-sim
PITCH task's expected per-position conditional entropy E[H(X0 | Xt)] equals the
substitution-only baseline E_{t~U(0,1)}[H_sub(t)] -- "insertions and deletions
included, but the pitch problem is on average no harder than uniform-t
substitutions alone."

Position-level (context-free) channel accounting under the EMPIRICAL pitch
prior, the same methodology as corruptor_entropy.py. Per pitch slot, with the
model conditioning on the t-vector (so H is computed given t, then averaged):

    q      = r_i / (1 + r_i)     P(slot is an inserted note), r_i = c_i * t_i
    r_d    = c_d * t_d           P(slot's pitch deleted; same for real/inserted)

    deleted slot     : H = H_b(q) + (1 - q) * H_Y          (target NUL w.p. q,
                       else the deleted pitch ~ empirical prior; deleted notes
                       are excluded from substitution by the corruptor)
    non-deleted slot : H = H_b(q) + (1 - q) * H_sub(t_sub) (identity bit +
                       substitution posterior; an inserted slot's target is
                       NUL, adding nothing beyond the identity bit)

    H_ms(t) = H_b(q) + (1-q) * [ r_d * H_Y + (1 - r_d) * H_sub(t_sub) ]

The identity term H_b(q) uses the rate-based prior (an upper bound: the actual
posterior P(ins | input pitch value, context) is sharper), so solved caps are
slightly conservative.

Key structural fact: insertions ADD the identity entropy H_b(q) but DILUTE the
substitution entropy by (1 - q) -- inserted slots carry no substitution
uncertainty. Whether parity is reachable depends on the size of the baseline
H_sub: for the NATIVE linear-beta pitch kernel (large H_sub average) moderate
caps balance exactly; for the H-matched schedules (H_sub average = H_Y/2 or
less) the small-q identity term H_b(q) ~ q*ln(1/q) always outruns the dilution
q*H_sub, so no small-cap solution exists (only a large-insertion branch that
reintroduces the NUL-flooding regime -- reported, not recommended).

t_i, t_d are drawn from the linear-slope density f(t) = (1 - s/2) + s*t
(distribution_slope in the corruptor; s=0 uniform). Substitution t is always
U(0,1) (matched-H protocol). Re-run this after changing the kernel, schedule,
or slope, and copy the chosen caps into mistake_sim_corruptors.py.

Usage: python MutualInformation/solve_mistake_rate_caps.py [--slope S]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mistake_sim_corruptors as msc  # noqa: E402  (path insert above)

K_PITCH = 128
N_GRID = 2001


def h_binary(q):
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return -q * np.log(q) - (1 - q) * np.log(1 - q)


def slope_density(t, s):
    return (1.0 - 0.5 * s) + s * t


def pitch_sub_curves():
    """H_sub(t) on a t-grid for each substitution schedule, empirical prior.

    Returns (t_grid, {schedule: H(t)}, H_Y) in nats.
    """
    emp = msc._load_empirical_priors()
    p0 = emp["p"][0]
    H_Y = float(emp["H_Y_per_cat"][0])
    t = np.linspace(0.0, 1.0, N_GRID)

    H_curve = msc.d3pm_entropy_curve(K_PITCH, "cpu", prior=p0).numpy()  # [T]
    steps = np.round(t * (msc._D3PM_T - 1)).astype(int)
    curves = {
        "native (match=None)": H_curve[steps],
        "match=mask":          t * H_Y,
        "match=uniform":       np.interp(t, emp["t_grid"], emp["H_uniform_table"][:, 0]),
    }
    return t, curves, H_Y


def expected_ms_entropy(c_i, c_d, H_sub_bar, H_Y, t, f):
    """E over (t_i, t_d, t_sub) of H_ms, with t_i, t_d ~ f and t_sub ~ U."""
    q = c_i * t / (1.0 + c_i * t)
    A = np.trapezoid(f * h_binary(q), t)        # E[H_b(q)]
    B = np.trapezoid(f * (1.0 - q), t)          # E[1 - q]
    r_d_bar = c_d * np.trapezoid(f * t, t)      # E[r_d]
    return A + B * (r_d_bar * H_Y + (1.0 - r_d_bar) * H_sub_bar), A, B, r_d_bar


def solve_cd_given_ci(c_i, H_sub_bar, H_Y, t, f):
    """c_d achieving parity for a fixed c_i, or None if infeasible in [0, 1]."""
    _, A, B, _ = expected_ms_entropy(c_i, 0.0, H_sub_bar, H_Y, t, f)
    inner = (H_sub_bar - A) / B
    Et = np.trapezoid(f * t, t)
    r_d_bar = (inner - H_sub_bar) / (H_Y - H_sub_bar)
    c_d = r_d_bar / Et
    return c_d if 0.0 <= c_d <= 1.0 else None


def solve_shared_cap(H_sub_bar, H_Y, t, f):
    """Smallest c with H_ms(c, c) = H_sub_bar, via scan + bisection."""
    grid = np.linspace(1e-4, 1.0, 400)
    vals = np.array([expected_ms_entropy(c, c, H_sub_bar, H_Y, t, f)[0] - H_sub_bar
                     for c in grid])
    sign_change = np.where(np.diff(np.sign(vals)) != 0)[0]
    if len(sign_change) == 0:
        return None
    lo, hi = grid[sign_change[0]], grid[sign_change[0] + 1]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        v = expected_ms_entropy(mid, mid, H_sub_bar, H_Y, t, f)[0] - H_sub_bar
        if np.sign(v) == np.sign(expected_ms_entropy(lo, lo, H_sub_bar, H_Y, t, f)[0] - H_sub_bar):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slope", type=float, default=0.0,
                    help="distribution_slope for the ins/del t density (default 0 = uniform)")
    args = ap.parse_args()
    s = args.slope

    t, curves, H_Y = pitch_sub_curves()
    f = slope_density(t, s)
    Et = np.trapezoid(f * t, t)
    print(f"Empirical pitch entropy H_Y = {H_Y:.4f} nats   |   slope s = {s}  (E[t] = {Et:.4f})")

    for name, H in curves.items():
        H_sub_bar = np.trapezoid(H, t)
        print(f"\n=== {name} ===")
        print(f"  baseline E_t~U[H_sub(t)] = {H_sub_bar:.4f} nats  "
              f"(= {H_sub_bar / H_Y * 100:.1f}% of H_Y)")

        shared = solve_shared_cap(H_sub_bar, H_Y, t, f)
        if shared is not None:
            H_at, A, B, rd = expected_ms_entropy(shared, shared, H_sub_bar, H_Y, t, f)
            q_bar = 1.0 - B
            print(f"  SHARED cap solution: c_i = c_d = {shared:.4f}")
            print(f"    -> E[inserted share of slots] = {q_bar * 100:.1f}%   "
                  f"E[deleted fraction] = {rd * 100:.1f}%   "
                  f"identity term = {A:.4f} nats   check H_ms = {H_at:.4f}")
        else:
            print("  SHARED cap: no solution in (0, 1] -- parity unreachable with c_i = c_d.")

        print("  c_d for fixed c_i (None = infeasible, i.e. would need c_d < 0 or > 1):")
        for c_i in (0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0):
            c_d = solve_cd_given_ci(c_i, H_sub_bar, H_Y, t, f)
            print(f"    c_i = {c_i:<5} -> c_d = " + (f"{c_d:.4f}" if c_d is not None else "None"))


if __name__ == "__main__":
    main()
