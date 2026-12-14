"""First-order saddle-point solvers for the MDP linear program, and how they compare
with value iteration and policy iteration.  A companion to "Value Functions Are Not Just
Expected Returns" (see its section "Other Methods for Optimization?").

The linear program over joint state-action frequencies u(s,a) = δ(s) π(a|s) is

    max_{u >= 0}  rᵀu   s.t.  K u = b,     b = (1-γ) p0,
    (K u)(s') = Σ_a u(s',a) - γ Σ_{s,a} p(s'|s,a) u(s,a),

with Lagrangian L(u, v) = rᵀu + vᵀ(b - K u), maximized over u >= 0 and minimized over v.
The saddle point is (u*, v*), where v* is the optimal value function.

Findings (run this file to reproduce; costs are counted in matrix-vector products):

  * Extragradient with a guessed step (η = 0.1) is very slow, and
    on a 50-state MDP it makes no progress in 40k products.
  * Steps tied to ‖K‖ (η < 1/‖K‖) make PDHG (Chambolle and Pock) converge, sublinearly.
  * Restarting to the running average when the KKT error has dropped enough gives linear
    convergence (restarted PDHG, as in PDLP).
  * A primal weight ω, with primal step η/ω and dual step η ω, removes most of the initial
    plateau.  ω ≈ 1/(1-γ) is a good default: v* has entries of size ~‖r‖/(1-γ), but the primal
    mass is only Σ u = 1-γ.  PDLP adapts ω at restarts instead.
  * Diagonal (Pock-Chambolle) preconditioning did not help on these problems.
  * Even the best of these needs thousands of products where value iteration needs ~200 and
    policy iteration a handful of solves: VI and PI exploit the contraction and exact solves.

Best response: with no augmentation
(ρ = 0) and Σ u = 1, the u-player's best response to an arbitrary v is an LP over the simplex,
so it is a vertex: all mass on the single (s,a) with the largest Bellman residual
r(s,a) + γ Σ p(s'|s,a) v(s') - v(s).  It is not the greedy policy's occupancy measure.  Greedy
is the best response in the policy parameterization, u = δ_π π with δ = δ_π held fixed (the
block-coordinate view), not in the joint u parameterization.
"""
import numpy as np


class MDP:
    "A random finite MDP with p[s,a,s'], r[s,a], p0, γ (the value-functions blog post's setup)."

    def __init__(self, S=12, A=4, γ=0.9, seed=0):
        rng = np.random.default_rng(seed)
        self.S, self.A, self.γ = S, A, γ
        self.p = rng.dirichlet(np.full(S, 0.3), size=(S, A))
        self.r = rng.uniform(-1, 1, size=(S, A))
        self.p0 = rng.dirichlet(np.ones(S))
        self.b = (1 - γ) * self.p0
        self.K = np.repeat(np.eye(S), A, axis=1) - γ * self.p.reshape(S * A, S).T

    def q(self, v): return self.r + self.γ * self.p @ v

    def v_star(self, tol=1e-13):
        v = np.zeros(self.S)
        while True:
            v, v_old = self.q(v).max(axis=1), v
            if np.abs(v - v_old).max() < tol: return v

    def J(self, π):
        P = np.einsum('sa,sat->st', π, self.p)
        δ = np.linalg.solve(np.eye(self.S) - self.γ * P.T, self.b)
        return δ @ np.einsum('sa,sa->s', π, self.r)

    def policy(self, u):
        "π(a|s) = u(s,a) / Σ_a u(s,a), uniform where u(s,·) = 0."
        U = u.reshape(self.S, self.A)
        d = U.sum(axis=1, keepdims=True)
        return np.where(d > 0, U / np.where(d > 0, d, 1), 1 / self.A)

    def kkt(self, u, v):
        "Primal infeasibility, dual infeasibility and duality gap, combined."
        r = self.r.ravel()
        return np.sqrt(np.sum((self.K @ u - self.b)**2)
                       + np.sum(np.maximum(0, r - self.K.T @ v)**2)
                       + (r @ u - self.b @ v)**2)


# Solvers.  Each is a generator of (u, v) iterates and declares its cost per iteration.

def extragradient(M, η):
    r, K, b = M.r.ravel(), M.K, M.b
    u, v = np.zeros(K.shape[1]), np.zeros(K.shape[0])
    while True:
        uh, vh = np.maximum(u + η * (r - K.T @ v), 0), v - η * (b - K @ u)
        u, v = np.maximum(u + η * (r - K.T @ vh), 0), v - η * (b - K @ uh)
        yield u, v
extragradient.cost = 4


def pdhg(M, η, ω=1.0, restart=False, check=64, β=0.2):
    """Primal-dual hybrid gradient (Chambolle and Pock) with primal step η/ω and dual step η ω,
    which converges when η ‖K‖ < 1.  With restart=True, every `check` iterations, restart from
    the running average (or the current iterate, whichever has the smaller KKT error) once the
    KKT error has dropped below β times its value at the last restart."""
    r, K, b = M.r.ravel(), M.K, M.b
    τ, σ = η / ω, η * ω
    u, v = np.zeros(K.shape[1]), np.zeros(K.shape[0])
    n, su, sv, e0 = 0, 0 * u, 0 * v, M.kkt(u, v)
    while True:
        u1 = np.maximum(u + τ * (r - K.T @ v), 0)
        v = v - σ * (b - K @ (2 * u1 - u))
        u = u1
        if restart:
            n += 1; su += u; sv += v
            if n % check == 0:
                candidates = [(M.kkt(su / n, sv / n), su / n, sv / n), (M.kkt(u, v), u, v)]
                e, uc, vc = min(candidates, key=lambda c: c[0])
                if e <= β * e0:
                    u, v, n, su, sv, e0 = uc.copy(), vc.copy(), 0, 0 * u, 0 * v, e
        yield u, v
pdhg.cost = 2


def products_to(M, solver, cost, tol, budget):
    "Matrix-vector products until ‖v - v*‖∞ < tol (None if the budget runs out)."
    v_star = M.v_star()
    for t, (u, v) in enumerate(solver, 1):
        if np.abs(v - v_star).max() < tol: return t * cost
        if t * cost >= budget: return None


def value_iteration_products(M, tol):
    v_star, v = M.v_star(), np.zeros(M.S)
    for t in range(1, 100000):
        v = M.q(v).max(axis=1)
        if np.abs(v - v_star).max() < tol: return t


# Tests

def test_restarted_pdhg_with_primal_weight_converges():
    M = MDP(S=12, A=4)
    η = 0.9 / np.linalg.norm(M.K, 2)
    v_star = M.v_star()
    for t, (u, v) in enumerate(pdhg(M, η, ω=1 / (1 - M.γ), restart=True), 1):
        if t == 3000: break
    assert np.abs(v - v_star).max() < 1e-8
    π_star = np.eye(M.A)[M.q(v_star).argmax(axis=1)]
    assert np.isclose(M.J(M.policy(u)), M.J(π_star))


def test_best_response_is_a_vertex():
    "With ρ = 0 and Σ u = 1, the best response to any v is the (s,a) with the largest Bellman residual."
    from scipy.optimize import linprog
    M = MDP(S=12, A=4)
    v = np.random.default_rng(1).uniform(-1, 1, M.S)
    residual = M.r.ravel() - M.K.T @ v
    assert np.allclose(residual.reshape(M.S, M.A), M.q(v) - v[:, None])
    res = linprog(-residual, A_eq=np.ones((1, M.S * M.A)), b_eq=[1], bounds=(0, None), method='highs')
    assert (res.x > 1e-9).sum() == 1 and np.isclose(res.x[residual.argmax()], 1)


if __name__ == '__main__':
    budget = 60000
    for S, A in [(12, 4), (50, 5)]:
        M = MDP(S=S, A=A)
        η = 0.9 / np.linalg.norm(M.K, 2)
        ω = 1 / (1 - M.γ)
        print(f'S={S} A={A} γ={M.γ}: matrix-vector products until ‖v - v*‖∞ < 1e-8 (budget {budget})')
        rows = [
            ('extragradient, η = 0.1', extragradient(M, 0.1), extragradient.cost),
            ('PDHG, η = 0.9/‖K‖', pdhg(M, η), pdhg.cost),
            ('restarted PDHG', pdhg(M, η, restart=True), pdhg.cost),
            (f'restarted PDHG, ω = 1/(1-γ) = {ω:g}', pdhg(M, η, ω=ω, restart=True), pdhg.cost),
        ]
        for name, solver, cost in rows:
            print(f'  {name:36s} {products_to(M, solver, cost, 1e-8, budget)}')
        print(f'  {"value iteration":36s} {value_iteration_products(M, 1e-8)}')
