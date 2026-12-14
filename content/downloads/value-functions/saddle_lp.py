"""
Saddle-point methods for the linear program in "Value Functions Are Not Just Expected Returns,"
compared with value iteration.  See the post's section "Other Methods for Optimization?".
Run with

    python saddle_lp.py        # prints the comparison; or: pytest saddle_lp.py

It uses the post's MDP class and notation (from test_value_functions.py, in this folder).  The
linear program over the joint state-action frequencies μ(s,a) = δ(s) π(a|s) is

    max_{μ >= 0}  Σ_{s,a} μ(s,a) r(s,a)
    s.t.          Σ_a μ(s',a) = b(s') + γ Σ_{s,a} μ(s,a) p(s'|s,a)   for every s'.

Write the balance constraints as K μ = b, where K is the constraint matrix,
(K μ)(s') = Σ_a μ(s',a) - γ Σ_{s,a} p(s'|s,a) μ(s,a).  The Lagrangian (without the multipliers
on μ >= 0, which the projection onto μ >= 0 takes care of) is

    L(μ, λ) = Σ_{s,a} μ(s,a) r(s,a) + λᵀ(b - K μ),

maximized over μ >= 0 and minimized over λ.  Its saddle point is (μ*, v*): the multipliers are
the optimal value function.  The methods below differ only in how they step on μ and λ.

What the comparison shows (costs in matrix-vector products with K or Kᵀ):

  * Extragradient with a guessed step size (α = 0.1) is very slow; on a 50-state MDP it makes
    no progress in 40,000 products.
  * PDHG (Chambolle and Pock, 2011) with a step size tied to the constraint matrix, α < 1/‖K‖,
    converges, but sublinearly.
  * Restarting from the running average once the KKT error has dropped enough gives linear
    convergence on linear programs (Applegate, Hinder, Lu, and Lubin, 2023).
  * A primal weight ω, with primal step α/ω and dual step α ω (Applegate et al., 2021, PDLP),
    removes most of the slow start.  ω = 1/(1-γ) works well: v* has entries of size
    ‖r‖/(1-γ), while the primal variables carry total mass only Σ μ = 1-γ.
  * Even then, value iteration needs far fewer products, because it exploits the contraction.

Best response.  Against fixed multipliers λ, the Lagrangian is linear in μ, with coefficient
r(s,a) + γ Σ_s' p(s'|s,a) λ(s') - λ(s) = q_λ(s,a) - λ(s) = -η(s,a), the negated slack of the
dual constraint for (s,a).  Over μ >= 0 with Σ μ = 1, the best response is therefore a vertex:
all mass on the single (s,a) whose dual constraint is most violated.  It is not the greedy
policy's occupancy measure; greedy is the best response in π with δ held fixed (the post's
block-coordinate step), not in μ.
"""
import numpy as np
from test_value_functions import MDP, greedy


def constraint_matrix(M):
    "K, with (K μ)(s') = Σ_a μ(s',a) - γ Σ_{s,a} p(s'|s,a) μ(s,a), for μ flattened to [s*A + a]."
    return np.repeat(M.I, M.A, axis=1) - M.γ * M.p.reshape(M.S * M.A, M.S).T


def kkt_error(M, K, μ, λ):
    "Primal infeasibility, dual infeasibility (negative slack), and the duality gap, combined."
    r = M.r.ravel()
    return np.sqrt(np.sum((K @ μ - M.b)**2) + np.sum(np.maximum(0, r - K.T @ λ)**2)
                   + (r @ μ - M.b @ λ)**2)


def policy(M, μ):
    "Recover π(a|s) = μ(s,a)/δ(s), where δ(s) = Σ_a μ(s,a) (uniform where δ(s) = 0)."
    μ = μ.reshape(M.S, M.A)
    δ = μ.sum(axis=1, keepdims=True)
    return np.where(δ > 0, μ / np.where(δ > 0, δ, 1), 1 / M.A)


# The solvers are generators of iterates (μ, λ).  Each step ascends in μ (projected onto
# μ >= 0) and descends in λ.

def extragradient(M, α):
    K, r, b = constraint_matrix(M), M.r.ravel(), M.b
    μ, λ = np.zeros(M.S * M.A), np.zeros(M.S)
    while True:
        μh, λh = np.maximum(μ + α * (r - K.T @ λ), 0), λ - α * (b - K @ μ)
        μ, λ = np.maximum(μ + α * (r - K.T @ λh), 0), λ - α * (b - K @ μh)
        yield μ, λ
extragradient.cost = 4                    # matrix-vector products per step


def pdhg(M, α, ω=1.0, restart=False, check=64, β=0.2):
    """PDHG with primal step α/ω and dual step α ω; it converges when α ‖K‖ < 1.  With
    restart=True, every `check` steps, restart from the running average (or the current
    iterate, whichever has the smaller KKT error) once the KKT error is below β times its value
    at the last restart."""
    K, r, b = constraint_matrix(M), M.r.ravel(), M.b
    μ, λ = np.zeros(M.S * M.A), np.zeros(M.S)
    n, sum_μ, sum_λ, e0 = 0, 0 * μ, 0 * λ, kkt_error(M, K, μ, λ)
    while True:
        μ_new = np.maximum(μ + α / ω * (r - K.T @ λ), 0)
        λ = λ - α * ω * (b - K @ (2 * μ_new - μ))
        μ = μ_new
        if restart:
            n += 1; sum_μ += μ; sum_λ += λ
            if n % check == 0:
                e, μ_r, λ_r = min([(kkt_error(M, K, sum_μ / n, sum_λ / n), sum_μ / n, sum_λ / n),
                                   (kkt_error(M, K, μ, λ), μ, λ)], key=lambda c: c[0])
                if e <= β * e0:
                    μ, λ, n, sum_μ, sum_λ, e0 = μ_r.copy(), λ_r.copy(), 0, 0 * μ, 0 * λ, e
        yield μ, λ
pdhg.cost = 2


def products_to(M, solver, cost, tol=1e-8, budget=60000):
    "Matrix-vector products until ‖λ - v*‖∞ < tol, or None if the budget runs out."
    v_star = M.v_star()
    for t, (μ, λ) in enumerate(solver, 1):
        if np.abs(λ - v_star).max() < tol: return t * cost
        if t * cost >= budget: return None


def value_iteration_products(M, tol=1e-8):
    "Value iteration, λ <- max_a q_λ(·, a): one product with p per step."
    v_star, λ = M.v_star(), np.zeros(M.S)
    for t in range(1, 100000):
        λ = M.q(λ).max(axis=1)
        if np.abs(λ - v_star).max() < tol: return t


def test_restarted_pdhg_finds_the_saddle_point():
    "Restarted PDHG with ω = 1/(1-γ) reaches λ = v*, and the policy recovered from μ is optimal."
    M = MDP()
    α = 0.9 / np.linalg.norm(constraint_matrix(M), 2)
    for t, (μ, λ) in enumerate(pdhg(M, α, ω=1 / (1 - M.γ), restart=True), 1):
        if t == 3000: break
    assert np.allclose(λ, M.v_star(), atol=1e-8)
    assert np.isclose(M.J(policy(M, μ)), M.J(greedy(M.q_star())))


def test_best_response_is_a_vertex():
    "With Σ μ = 1, the best response to any λ puts all its mass on the most violated dual constraint."
    from scipy.optimize import linprog
    M = MDP()
    λ = M.rng.uniform(-1, 1, M.S)
    K, r = constraint_matrix(M), M.r.ravel()
    coefficient = r - K.T @ λ                              # ∂L/∂μ(s,a)
    assert np.allclose(coefficient.reshape(M.S, M.A), -M.slack(λ))
    res = linprog(-coefficient, A_eq=np.ones((1, M.S * M.A)), b_eq=[1], bounds=(0, None),
                  method='highs')
    assert (res.x > 1e-9).sum() == 1
    assert np.isclose(res.x.reshape(M.S, M.A)[np.unravel_index(M.slack(λ).argmin(), (M.S, M.A))], 1)


if __name__ == '__main__':
    for S, A in [(12, 4), (50, 5)]:
        M = MDP(S=S, A=A)
        α = 0.9 / np.linalg.norm(constraint_matrix(M), 2)
        ω = 1 / (1 - M.γ)
        print(f'{S} states, {A} actions, γ = {M.γ}: matrix-vector products until ‖λ - v*‖∞ < 1e-8')
        for name, solver, cost in [
                ('extragradient, α = 0.1', extragradient(M, 0.1), extragradient.cost),
                ('PDHG, α = 0.9/‖K‖', pdhg(M, α), pdhg.cost),
                ('restarted PDHG', pdhg(M, α, restart=True), pdhg.cost),
                (f'restarted PDHG, ω = 1/(1-γ) = {ω:g}', pdhg(M, α, ω=ω, restart=True), pdhg.cost)]:
            n = products_to(M, solver, cost)
            print(f'  {name:36s} {n if n else "none within 60,000"}')
        print(f'  {"value iteration":36s} {value_iteration_products(M)}')
