"""
Numerical checks for "Value Functions Are Not Just Expected Returns."

Each test checks one claim in the post.  Run with

    python test_value_functions.py        # or: pytest test_value_functions.py

Requires numpy and scipy (scipy >= 1.7 for the LP duals from HiGHS).

Conventions (as in the post):
  P[s,a,t] = p(t | s, a),  r[s,a],  p0[s],  0 <= gamma < 1,  pi[s,a] = pi(a | s)
  delta = normalized occupancy measure (sums to one)
  J(pi) = sum_{s,a} delta_pi(s) pi(a|s) r(s,a) = (1 - gamma) p0 . V_pi
"""
import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp, softmax


# ----------------------------------------------------------------------------
# A random MDP and the basic quantities

class MDP:
    def __init__(self, S=12, A=4, gamma=0.9, seed=0):
        rng = np.random.default_rng(seed)
        self.S, self.A, self.gamma = S, A, gamma
        self.P = rng.dirichlet(np.ones(S) * 0.3, size=(S, A))   # P[s,a,:] is a distribution
        self.r = rng.uniform(-1, 1, size=(S, A))
        self.p0 = rng.dirichlet(np.ones(S))                       # p0 > 0 everywhere
        self.rng = rng

    def random_policy(self):
        return self.rng.dirichlet(np.ones(self.A), size=self.S)

    def P_pi(self, pi):  return np.einsum('sa,sat->st', pi, self.P)
    def r_pi(self, pi):  return np.einsum('sa,sa->s', pi, self.r)

    def V(self, pi):
        "Policy evaluation: V = r_pi + gamma P_pi V."
        return np.linalg.solve(np.eye(self.S) - self.gamma * self.P_pi(pi), self.r_pi(pi))

    def Q(self, pi, V=None):
        V = self.V(pi) if V is None else V
        return self.r + self.gamma * self.P @ V

    def occupancy(self, pi):
        "delta = (1-gamma) p0 + gamma P_pi^T delta."
        γ = self.gamma
        return np.linalg.solve(np.eye(self.S) - γ * self.P_pi(pi).T, (1 - γ) * self.p0)

    def J(self, pi):
        "Utility via the 'forward pass': J = sum delta pi r."
        return np.einsum('s,sa,sa->', self.occupancy(pi), pi, self.r)

    # The Lagrangian of  max_{pi, delta} sum delta pi r  s.t.  delta = (1-γ) p0 + γ P_pi^T delta
    def constraint(self, pi, delta, b=None):
        γ = self.gamma
        b = (1 - γ) * self.p0 if b is None else b
        return b + γ * np.einsum('s,sa,sat->t', delta, pi, self.P) - delta

    def L(self, pi, delta, lam):
        return np.einsum('s,sa,sa->', delta, pi, self.r) + lam @ self.constraint(pi, delta)

    def grad_L(self, pi, delta, lam):
        "Gradients of the Lagrangian with respect to (pi, delta, lambda)."
        γ = self.gamma
        Qlam = self.r + γ * self.P @ lam                  # one-step lookahead with lambda
        d_pi = delta[:, None] * Qlam                      # the gradient for the policy
        d_delta = np.einsum('sa,sa->s', pi, Qlam) - lam   # = 0  <=>  lam = v_pi     (backward pass)
        d_lam = self.constraint(pi, delta)                # = 0  <=>  delta = delta_pi (forward pass)
        return d_pi, d_delta, d_lam

    def value_iteration(self, tol=1e-13):
        V = np.zeros(self.S)
        while True:
            V1 = (self.r + self.gamma * self.P @ V).max(axis=1)
            if np.abs(V1 - V).max() < tol: return V1
            V = V1


def fd_grad(f, x, eps=1e-6):
    "Central-difference gradient of scalar f at array x."
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x); e[i] = eps
        g[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def greedy(Q):
    pi = np.zeros_like(Q)
    pi[np.arange(Q.shape[0]), Q.argmax(axis=1)] = 1
    return pi


def solve_primal_lp(M):
    """max_mu sum mu r  s.t.  sum_a mu(t,a) = (1-γ) p0(t) + γ sum_{s,a} mu(s,a) P(t|s,a),  mu >= 0.
    Returns the solution and HiGHS's dual values."""
    S, A, γ = M.S, M.A, M.gamma
    A_eq = np.zeros((S, S * A))
    for t in range(S):
        for s in range(S):
            for a in range(A):
                A_eq[t, s * A + a] = (t == s) - γ * M.P[s, a, t]
    res = linprog(-M.r.flatten(), A_eq=A_eq, b_eq=(1 - γ) * M.p0,
                  bounds=[(0, None)] * (S * A), method='highs')
    assert res.success, res.message
    return res


def solve_dual_lp(M):
    "min_lam (1-γ) p0 . lam  s.t.  lam(s) >= r(s,a) + γ sum_t P(t|s,a) lam(t)."
    S, A, γ = M.S, M.A, M.gamma
    A_ub = np.zeros((S * A, S)); b_ub = np.zeros(S * A)
    for s in range(S):
        for a in range(A):
            A_ub[s * A + a] = γ * M.P[s, a] - np.eye(S)[s]
            b_ub[s * A + a] = -M.r[s, a]
    res = linprog((1 - M.gamma) * M.p0, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(None, None)] * S, method='highs')
    assert res.success, res.message
    return res


# ----------------------------------------------------------------------------
# Tests

def test_program_for_J():
    "The program for J in the post, verbatim, agrees with the definition of J."
    M = MDP()
    r, p, γ, p0 = M.r, M.P, M.gamma, M.p0
    b = (1-γ) * p0                                 # restart mass
    I = np.eye(len(b))

    def J(π):                                      # arrays π[s,a], r[s,a], p[s,a,s']
        r_π = np.einsum('sa,sa->s', π, r)          # expected reward in each state
        P_π = np.einsum('sa,sat->st', π, p)        # one-step transition matrix
        δ = np.linalg.solve(I - γ * P_π.T, b)      # how often each state is visited
        return δ @ r_π                             # the average reward under δ

    for _ in range(10):
        π = M.random_policy()
        assert np.isclose(J(π), M.J(π))
        assert np.isclose(J(π), (1 - γ) * p0 @ M.V(π))


def test_occupancy_and_utility():
    "delta_pi is a distribution, and both ways of computing J agree."
    M = MDP()
    for _ in range(10):
        pi = M.random_policy()
        d = M.occupancy(pi)
        assert np.all(d >= 0) and np.isclose(d.sum(), 1)
        assert np.isclose(M.J(pi), (1 - M.gamma) * M.p0 @ M.V(pi))


def test_occupancy_series():
    """delta(s) = (1-γ) sum_t γ^t Pr[s_t = s]: the series agrees with the linear solve."""
    M = MDP()
    pi = M.random_policy()
    γ, P = M.gamma, M.P_pi(pi)
    d, p_t = np.zeros(M.S), M.p0.copy()      # p_t = distribution of s_t
    for t in range(2000):
        d += (1 - γ) * γ**t * p_t
        p_t = p_t @ P
    assert np.allclose(d, M.occupancy(pi))


def test_occupancy_is_restart_stationary():
    """delta is the stationary distribution of the chain that, at each step, restarts from p0
    with probability 1-γ and otherwise follows p and pi.  So J(pi) is that chain's long-run
    average reward per step."""
    M = MDP()
    pi = M.random_policy()
    γ = M.gamma
    K = γ * M.P_pi(pi) + (1 - γ) * np.outer(np.ones(M.S), M.p0)   # K[s, s'] = Pr[s -> s']
    assert np.allclose(K.sum(axis=1), 1)
    d = np.ones(M.S) / M.S
    for _ in range(2000):
        d = d @ K                                                     # power iteration
    assert np.allclose(d, M.occupancy(pi), atol=1e-12)

    # Simulate the restart chain and compare its long-run visit frequencies.
    rng = np.random.default_rng(0)
    T, s, counts, total = 200_000, rng.choice(M.S, p=M.p0), np.zeros(M.S), 0.0
    cum, r_pi = np.cumsum(K, axis=1), M.r_pi(pi)
    for u in rng.uniform(size=T):
        counts[s] += 1
        total += r_pi[s]
        s = min(np.searchsorted(cum[s], u), M.S - 1)
    assert np.allclose(counts / T, M.occupancy(pi), atol=0.01)
    assert np.isclose(total / T, M.J(pi), atol=0.01)                 # average reward = J(pi)
    assert np.isclose(d @ r_pi, M.J(pi))                              # exactly, in the limit


def test_lagrangian_gradients():
    "The hand-derived gradients of the Lagrangian match finite differences."
    M = MDP()
    pi = M.random_policy()
    d = M.rng.uniform(0, 1, M.S)
    lam = M.rng.normal(size=M.S)
    d_pi, d_delta, d_lam = M.grad_L(pi, d, lam)
    assert np.allclose(d_pi,    fd_grad(lambda x: M.L(x, d, lam), pi),  atol=1e-8)
    assert np.allclose(d_delta, fd_grad(lambda x: M.L(pi, x, lam), d),  atol=1e-8)
    assert np.allclose(d_lam,   fd_grad(lambda x: M.L(pi, d, x), lam),  atol=1e-8)


def test_vector_form():
    """For a fixed policy:  L(delta, lam) = delta^T r_pi + (b^T + γ delta^T P_pi - delta^T) lam,
    with gradients  b + γ P_pi^T delta - delta  (forward)  and  r_pi + γ P_pi lam - lam  (backward).
    Both passes use (I - γ P_pi)^{-1}, from the left and from the right, and they are the two
    ways to group  J = b^T (I - γ P_pi)^{-1} r_pi."""
    M = MDP()
    γ = M.gamma
    pi = M.random_policy()
    P, r, b, I = M.P_pi(pi), M.r_pi(pi), (1 - γ) * M.p0, np.eye(M.S)
    d = M.rng.uniform(0, 1, M.S)
    lam = M.rng.normal(size=M.S)
    Lvec = lambda d_, l_: d_ @ r + (b + γ * d_ @ P - d_) @ l_
    assert np.isclose(Lvec(d, lam), M.L(pi, d, lam))                       # same Lagrangian
    assert np.allclose(fd_grad(lambda x: Lvec(d, x), lam), b + γ * P.T @ d - d, atol=1e-8)
    assert np.allclose(fd_grad(lambda x: Lvec(x, lam), d), r + γ * P @ lam - lam, atol=1e-8)
    assert np.allclose(np.linalg.solve(I - γ * P.T, b), M.occupancy(pi))   # forward pass
    assert np.allclose(np.linalg.solve(I - γ * P, r), M.V(pi))             # backward pass
    G = np.linalg.inv(I - γ * P)
    assert np.allclose(b @ G, M.occupancy(pi))                             # δ^T = b^T (I - γP)^{-1}
    assert np.isclose((b @ G) @ r, M.J(pi))                                # group left: δ^T r_pi
    assert np.isclose(b @ (G @ r), M.J(pi))                                # group right: b^T v_pi


def test_forward_pass_is_occupancy():
    "dL/dlambda = 0  <=>  delta is the occupancy measure of pi."
    M = MDP()
    pi = M.random_policy()
    lam = M.rng.normal(size=M.S)
    assert np.allclose(M.grad_L(pi, M.occupancy(pi), lam)[2], 0)
    # ... and nothing else zeros it: the constraint is a nonsingular linear system in delta.
    d = M.rng.uniform(0, 1, M.S)
    assert np.abs(M.grad_L(pi, d, lam)[2]).max() > 1e-3


def test_backward_pass_is_policy_evaluation():
    "dL/ddelta = 0  <=>  lambda = V_pi (whatever delta is)."
    M = MDP()
    pi = M.random_policy()
    d = M.rng.uniform(0, 1, M.S)
    assert np.allclose(M.grad_L(pi, d, M.V(pi))[1], 0)
    # Solve dL/ddelta = 0 for lambda directly: it is the Bellman equation for V_pi.
    γ = M.gamma
    lam = np.linalg.solve(np.eye(M.S) - γ * M.P_pi(pi), M.r_pi(pi))
    assert np.allclose(lam, M.V(pi))


def test_policy_gradient_theorem():
    "At delta = delta_pi and lambda = v_pi:  total dJ_pi/dpi(a|s) = partial dL/dpi(a|s) = delta_pi(s) q_pi(s,a)."
    M = MDP()
    pi = M.random_policy()
    d, V = M.occupancy(pi), M.V(pi)
    d_pi = M.grad_L(pi, d, V)[0]
    assert np.allclose(d_pi, d[:, None] * M.Q(pi))
    assert np.allclose(d_pi, fd_grad(M.J, pi), atol=1e-8)      # the total derivative of J


def test_softmax_policy_gradient():
    "With pi = softmax(theta):  dJ/dtheta(s,a) = delta_pi(s) pi(a|s) A_pi(s,a)."
    M = MDP()
    theta = M.rng.normal(size=(M.S, M.A))
    pi = softmax(theta, axis=1)
    d, Q, V = M.occupancy(pi), M.Q(pi), M.V(pi)
    want = d[:, None] * pi * (Q - V[:, None])
    assert np.allclose(want, fd_grad(lambda t: M.J(softmax(t, axis=1)), theta), atol=1e-8)


def test_equivalent_constraint_gives_advantage():
    """Writing the balance constraint's left side as sum_a delta(s) pi(a|s) instead of delta(s)
    changes dL/dpi from delta Q to delta (Q - V) = delta A.  The two differ by delta(s) V(s) in
    every action, which is orthogonal to every direction that keeps pi on the simplex."""
    M = MDP()
    pi = M.random_policy()
    d, V, Q = M.occupancy(pi), M.V(pi), M.Q(pi)
    γ = M.gamma

    def L2(pi_):
        c = (1 - γ) * M.p0 + γ * np.einsum('s,sa,sat->t', d, pi_, M.P) - d * pi_.sum(axis=1)
        return np.einsum('s,sa,sa->', d, pi_, M.r) + V @ c

    g2 = fd_grad(L2, pi)
    assert np.allclose(g2, d[:, None] * (Q - V[:, None]), atol=1e-8)
    g1 = M.grad_L(pi, d, V)[0]
    for _ in range(10):                       # directions tangent to the simplex
        u = M.rng.normal(size=pi.shape); u -= u.mean(axis=1, keepdims=True)
        assert np.isclose((g1 * u).sum(), (g2 * u).sum())


def test_value_is_shadow_price():
    """V_pi(t) is the sensitivity of J to the right-hand side b(t) = (1-γ) p0(t) of the
    balance constraint: inject a little probability mass at state t, and J goes up by V_pi(t)."""
    M = MDP()
    pi = M.random_policy()
    γ = M.gamma
    b0 = (1 - γ) * M.p0

    def J_of_b(b):
        d = np.linalg.solve(np.eye(M.S) - γ * M.P_pi(pi).T, b)
        return np.einsum('s,sa,sa->', d, pi, M.r)

    assert np.allclose(fd_grad(J_of_b, b0), M.V(pi), atol=1e-8)


def test_lp_multipliers_are_optimal_values():
    """Solve the LP over mu = delta pi.  Its multipliers are V*, the multipliers on mu >= 0 are
    the disadvantages V* - Q* >= 0, complementary slackness holds, and there is no duality gap."""
    M = MDP()
    res = solve_primal_lp(M)
    mu = res.x.reshape(M.S, M.A)
    V_star = M.value_iteration()
    Q_star = M.r + M.gamma * M.P @ V_star

    # HiGHS reports d(objective)/d(b_eq) for the *minimization* of -J, so negate.
    lam = -res.eqlin.marginals
    eta = res.lower.marginals.reshape(M.S, M.A)
    assert np.allclose(lam, V_star, atol=1e-8)                         # lambda = V*
    assert np.allclose(eta, V_star[:, None] - Q_star, atol=1e-8)       # eta = -A*
    assert np.all(eta >= -1e-10)                                       # dual feasibility
    assert np.allclose(mu * eta, 0, atol=1e-10)                        # complementary slackness
    assert np.isclose(-res.fun, (1 - M.gamma) * M.p0 @ V_star)         # no duality gap

    # mu factors into the occupancy measure and policy of an optimal (greedy) policy
    pi_star = greedy(Q_star)
    assert np.allclose(mu, M.occupancy(pi_star)[:, None] * pi_star, atol=1e-8)

    # The dual LP, solved on its own, gives V* too.
    assert np.allclose(solve_dual_lp(M).x, V_star, atol=1e-8)


def test_value_polytope_and_dual_region():
    """The two-state MDP in the figure (example (d) of Dadashi et al., 2019).  Every V_pi lies
    below V*, every feasible lambda lies above it, and they meet only at V*.  A policy that
    always plays a in s has V_pi on the line where constraint (s, a) holds with equality."""
    M = MDP(S=2, A=2)
    M.P = np.array([[0.7, 0.3], [0.99, 0.01], [0.2, 0.8], [0.99, 0.01]]).reshape(2, 2, 2)
    M.r = np.array([-0.45, -0.1, 0.5, 0.5]).reshape(2, 2)
    M.p0 = np.ones(2) / 2
    γ, b = M.gamma, (1 - M.gamma) * M.p0
    V_star = M.value_iteration()
    slack = lambda lam: lam[:, None] - (M.r + γ * M.P @ lam)    # eta(s, a); >= 0 iff feasible

    rng = np.random.default_rng(0)
    for _ in range(500):
        p = rng.uniform(size=2)
        pi = np.stack([p, 1 - p], axis=1)                         # pi[s] = (pi(a1|s), pi(a2|s))
        V = M.V(pi)
        assert np.all(V <= V_star + 1e-12)                        # the polytope is below V*
        assert b @ V <= b @ V_star + 1e-12                        # J(pi) <= J*
        for s in range(2):                                        # the line theorem
            for a in range(2):
                pi_sa = pi.copy(); pi_sa[s] = np.eye(2)[a]
                assert np.isclose(slack(M.V(pi_sa))[s, a], 0)

        lam = V_star + rng.uniform(-1, 1, size=2)
        if np.all(slack(lam) >= 0):                               # dual feasible
            assert np.all(lam >= V_star - 1e-12) and b @ lam >= b @ V_star - 1e-12

    assert np.all(slack(V_star) >= -1e-12)                        # V* is feasible
    assert np.allclose(np.isclose(slack(V_star), 0, atol=1e-10).sum(axis=1), 1)   # one tight line per state
    assert np.allclose(solve_dual_lp(M).x, V_star, atol=1e-8)


def test_kkt_at_optimum():
    """The LP's Lagrangian  L(mu, lam, eta) = sum mu r + lam . (b + γ P^T mu - sum_a mu) + sum eta mu
    has dL/dmu(s,a) = Q_lam(s,a) - lam(s) + eta(s,a).  At mu* = delta_{pi*} pi*, lam = V*,
    eta = V* - Q*, every KKT condition holds."""
    M = MDP()
    γ = M.gamma
    V = M.value_iteration()
    Q = M.r + γ * M.P @ V
    pi = greedy(Q); mu = M.occupancy(pi)[:, None] * pi; eta = V[:, None] - Q

    def L(mu_, lam, eta_):
        c = (1 - γ) * M.p0 + γ * np.einsum('sa,sat->t', mu_, M.P) - mu_.sum(axis=1)
        return (mu_ * M.r).sum() + lam @ c + (eta_ * mu_).sum()

    assert np.allclose(fd_grad(lambda x: L(x, V, eta), mu), 0, atol=1e-8)   # stationarity in mu
    assert np.allclose(fd_grad(lambda x: L(mu, x, eta), V), 0, atol=1e-8)   # primal feasibility
    assert np.all(mu >= 0) and np.all(eta >= -1e-12)                        # mu >= 0, eta >= 0
    assert np.allclose(mu * eta, 0)                                         # complementary slackness


def test_policy_iteration_is_block_coordinate():
    """Block-coordinate ascent on the Lagrangian -- solve for delta, solve for lambda, then
    maximize over pi in the simplex with (delta, lambda) fixed -- is policy iteration.  It reaches
    the LP's optimum, and J never decreases."""
    M = MDP()
    J_star = -solve_primal_lp(M).fun
    pi = M.random_policy()
    Js = []
    for _ in range(100):
        d = M.occupancy(pi)                   # dL/dlambda = 0
        lam = M.V(pi)                         # dL/ddelta  = 0
        Js.append(M.L(pi, d, lam))            # = J(pi), since the constraint holds
        d_pi = M.grad_L(pi, d, lam)[0]        # = delta Q: L is linear in pi(.|s), so the
        new = greedy(d_pi)                    #   maximizer over the simplex is greedy in Q
        if np.allclose(new, pi): break
        pi = new
    assert np.all(np.diff(Js) >= -1e-12)
    assert np.isclose(Js[-1], J_star)
    assert len(Js) < 20


def test_average_reward_multiplier_is_gain():
    """Average reward: drop γ and add sum mu = 1.  The multiplier on the normalization constraint
    is the optimal average reward g, and the balance multipliers h satisfy the average-reward
    Bellman equation  g + h(s) = max_a r(s,a) + sum_t P(t|s,a) h(t)."""
    M = MDP(gamma=0.0)            # gamma unused; dense random P makes every policy ergodic
    S, A = M.S, M.A
    A_eq = np.zeros((S + 1, S * A))
    for t in range(S):
        for s in range(S):
            for a in range(A):
                A_eq[t, s * A + a] = (t == s) - M.P[s, a, t]
    A_eq[S] = 1
    b_eq = np.r_[np.zeros(S), 1.0]
    res = linprog(-M.r.flatten(), A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (S * A),
                  method='highs')
    assert res.success
    y = -res.eqlin.marginals
    h, g = y[:S], y[S]
    assert np.isclose(g, -res.fun)                                   # g = optimal gain
    assert np.allclose(g + h, (M.r + M.P @ h).max(axis=1), atol=1e-8)


def test_entropy_regularized():
    """Add τ times the conditional entropy of pi to the objective.  The same Lagrangian conditions
    give the soft Bellman equation lambda(s) = τ log sum_a exp(Q(s,a)/τ) and the policy
    pi(a|s) = exp((Q(s,a) - lambda(s)) / τ)."""
    M = MDP()
    γ, τ = M.gamma, 0.3

    # Soft value iteration
    V = np.zeros(M.S)
    for _ in range(2000):
        V = τ * logsumexp((M.r + γ * M.P @ V) / τ, axis=1)
    Q = M.r + γ * M.P @ V
    pi = np.exp((Q - V[:, None]) / τ)
    assert np.allclose(pi.sum(axis=1), 1)

    # Lagrangian in mu = delta pi, with the conditional entropy of pi
    def L(mu, lam):
        m = mu.sum(axis=1)
        H = -(mu * np.log(mu / m[:, None])).sum()
        c = (1 - γ) * M.p0 + γ * np.einsum('sa,sat->t', mu, M.P) - m
        return (mu * M.r).sum() + τ * H + lam @ c

    mu = M.occupancy(pi)[:, None] * pi
    # (small step: the entropy term curves sharply where mu is small)
    assert np.allclose(fd_grad(lambda x: L(x, V), mu, eps=1e-8), 0, atol=1e-6)   # dL/dmu = 0
    assert np.allclose(fd_grad(lambda x: L(mu, x), V), 0, atol=1e-8)             # dL/dlambda = 0

    # The regularized objective at the soft-optimal policy is (1-γ) p0 . V and beats others.
    def J_tau(p):
        d = M.occupancy(p)
        return np.einsum('s,sa,sa->', d, p, M.r - τ * np.log(p))
    assert np.isclose(J_tau(pi), (1 - γ) * M.p0 @ V)
    for _ in range(20):
        assert J_tau(M.random_policy()) <= J_tau(pi) + 1e-12


if __name__ == '__main__':
    import inspect, sys
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: inspect.getsourcelines(kv[1])[1]
                                           if inspect.isfunction(kv[1]) else 0)
             if n.startswith('test_') and inspect.isfunction(f)]
    for name, f in tests:
        f()
        print(f'✓ {name}')
    print(f'{len(tests)} checks passed')
