title: Value Functions Are Not Just Expected Returns
date: 2026-12-11
status: draft
comments: true
tags: RL, Lagrange-multipliers, optimization, linear-programming, implicit-function-theorem, gradient

<div style="background: #fff3cd; border-left: 4px solid #ffc107; padding: 12px 16px; margin-bottom: 1.5em; border-radius: 4px; font-size: 0.95em;"><p style="margin: 0;"><strong>Draft</strong> — This article is a work in progress. Content may change.</p></div>

The value function is usually introduced as an expected return: $V_\pi(s)$ is
the expected discounted reward of following the policy $\pi$ from state $s$.
That's a perfectly good definition, but it isn't the only way to arrive at the
value function, and the other way explains quite a bit.

In this post, I'll show how value functions arise as
[Lagrange multipliers](https://en.wikipedia.org/wiki/Lagrange_multiplier) when
we write policy optimization as a constrained optimization problem. Several
standard results then come out of the same calculation:

* Policy evaluation is a "backward pass" that propagates credit from rewards
  back to the states that lead to them.

* The policy gradient theorem falls out of the same Lagrangian in a few lines.

* The optimal value function is the solution to the *dual* of a linear
  program over state–action frequencies, and the (negated) advantage function
  is the slack in the dual's constraints.

* Policy iteration is block-coordinate ascent on the Lagrangian.

None of these facts is new on its own (the linear programming view goes back
to Manne, 1960), but I don't often see them presented together, as
consequences of one idea.

<a href="/blog/downloads/value-functions/test_value_functions.py" class="verified" target="_blank">✓</a> = numerically verified. Each check mark links to the test file,
[test_value_functions.py](/blog/downloads/value-functions/test_value_functions.py),
and hovering over it shows the name of the test.


### The Usual Story

Let $\langle \mathcal{S}, \mathcal{A}, p_0, p, r, \gamma \rangle$ be a Markov
decision process with finitely many states $\mathcal{S}$ and actions
$\mathcal{A}$, an initial-state distribution $p_0(s)$, a transition
distribution $p(s' \mid s, a)$, a reward $r(s,a)$, and a discount factor $0 \le
\gamma < 1$. A policy $\pi(a \mid s)$ picks actions. A bold
lowercase letter is a vector with one entry per state (e.g., $\mathbf{p}_0$ has
entries $p_0(s)$), and a bold uppercase letter is a matrix. We want the policy with the
largest (normalized<footnote>The factor $(1-\gamma)$ makes the weights
$(1-\gamma)\gamma^t$ sum to one, so $J$ is a weighted *average* of rewards,
on the same scale as $r$. It doesn't change which policy is best. Below, it
gives the occupancy measure total mass one, and it ends up in exactly one
place: the restart mass $\mathbf{b} = (1-\gamma)\, \mathbf{p}_0$ on the right-hand side of the
balance equations. The value function keeps its usual, unnormalized
definition, so $J(\pi) = (1-\gamma) \sum_s p_0(s)\, V_\pi(s) = \sum_s b(s)\,
V_\pi(s)$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility" class="verified" target="_blank">✓</a></footnote>) discounted return,

$$
J(\pi) = (1-\gamma)\, \mathbb{E}\left[ \sum_{t=0}^\infty \gamma^t \, r(s_t, a_t) \right],
$$

where the expectation is over trajectories with $s_0 \sim p_0$, $a_t \sim
\pi(\cdot \mid s_t)$, and $s_{t+1} \sim p(\cdot \mid s_t, a_t)$.

The usual story introduces the value function $V_\pi(s)$ as the expected
return starting from state $s$ (we'll write $\mathbf{v}_\pi$ for the vector of
these values), shows that it satisfies the Bellman equation,

$$
V_\pi(s) = \sum_a \pi(a \mid s) \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s, a) \, V_\pi(s') \right),
$$

and defines

$$
\begin{align*}
Q_\pi(s,a) &= r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, V_\pi(s'), \\
A_\pi(s,a) &= Q_\pi(s,a) - V_\pi(s).
\end{align*}
$$

 Then come the theorems:
the policy gradient theorem, policy improvement, the linear programming
formulation, ... each with its own proof and its own bag of tricks.

The value function is presented as a *definition* that turns out to be useful.
Let's see where it comes from instead, and why it keeps showing up.


## Value Functions by the Method of Lagrange Multipliers

If we were writing *a program* to compute $J(\pi)$, we wouldn't sum over
infinitely long trajectories. We'd compute how often each state is visited, and
average the rewards under that distribution:

```python
def J(π):
    δ = solve(I - γ * P_π.T, (1-γ) * p0)     # how often each state is visited
    return sum(δ[s] * π[s,a] * r[s,a] for s in S for a in A)
```

where $P_\pi(s, s') = \sum_a \pi(a \mid s)\, p(s' \mid s, a)$ is the probability
of moving from $s$ to $s'$ in one step. The intermediate variable $\boldsymbol{\delta}$ is the
(discounted) *occupancy measure*,

$$
\delta(s) = (1-\gamma) \sum_{t=0}^\infty \gamma^t \Pr[s_t = s].
$$

It measures how much time the policy spends in state $s$, where a visit at time
$t$ counts $\gamma^t$. The factor $(1-\gamma)$ makes it a probability
distribution over states.<a href="/blog/downloads/value-functions/test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility, test_occupancy_series" class="verified" target="_blank">✓</a>
Another way to read it: modify the process so that, at every step, with
probability $1-\gamma$ it *restarts* from a fresh state $s \sim p_0$ instead of
following $p$. That process runs forever, and $\boldsymbol{\delta}$ is its stationary
distribution, i.e., the long-run fraction of time it spends in each
state.<a href="/blog/downloads/value-functions/test_value_functions.py#test_occupancy_is_restart_stationary" title="test_occupancy_is_restart_stationary" class="verified" target="_blank">✓</a><footnote>A
related reading *ends* the episode with probability $1-\gamma$ at each step,
e.g., by moving to an absorbing state with zero reward. Then $\delta(s)$ is
$(1-\gamma)$ times the expected number of visits to $s$ before the episode ends,
or, equivalently, the probability that $s$ is the last state visited (the
episode ends right after time $t$ with probability $(1-\gamma)\gamma^t$, which
is exactly the weight on $\Pr[s_t = s]$). It is *not* the stationary
distribution of the chain with the absorbing state, which puts all its mass
on the absorbing state. The restart version avoids that confusion, and its
stationarity conditions are the balance equations below.</footnote>
In the program, we don't compute $\boldsymbol{\delta}$ from the infinite sum. Instead, it is
the unique solution to the *balance equations*:<footnote>Sum the balance equations
below over $s'$: the total mass $m = \sum_{s} \delta(s)$ satisfies
$m = (1-\gamma) + \gamma m$, so $m = 1$. That's why we never need
to add a sum-to-one constraint (but see the average-reward case
<a href="#vf-generalizations">below</a>).</footnote> the probability mass in
state $s'$ either arrived by a restart, $(1-\gamma)\, p_0(s')$, or flowed in along
a transition (possibly from $s'$ itself).

Here's the same computation, written as a constrained optimization problem
with one balance constraint for each state $s'$:

$$
\begin{align*}
\underset{\pi}{\text{argmax}}\ & \sum_{s,a} \delta(s)\, \pi(a \mid s)\, r(s,a) \\
\text{s.t.} \quad
\delta(s') &= (1-\gamma)\, p_0(s') + \gamma \sum_{s,a} \delta(s)\, \pi(a \mid s)\, p(s' \mid s, a)
\end{align*}
$$

The variables fall into three categories:

* **input variables** ($\pi$): the policy.

* **intermediate variables** ($\boldsymbol{\delta}$): defined by the balance equations.
  These constraints are *cyclic*: $\delta(s')$ depends on $\delta(s)$, which
  can depend on $\delta(s')$, so computing $\boldsymbol{\delta}$ takes a linear solve.

* **output variable**: the expected reward under $\boldsymbol{\delta}$ and $\pi$.

(We also need $\pi(\cdot \mid s)$ to be a distribution. I'll ignore that
constraint until the policy needs optimizing.)

#### The Lagrangian

Attach a multiplier $\lambda(s')$ to each balance equation. Writing $b(s') =
(1-\gamma)\,p_0(s')$ for the mass that enters $s'$ by restarting,

$$
\begin{align*}
& \mathcal{L}(\pi, \boldsymbol{\delta}, \boldsymbol{\lambda}) = \sum_{s,a} \delta(s)\, \pi(a \mid s)\, r(s,a) \\
& \quad + \sum_{s'} \lambda(s') \Big( b(s') + \gamma \sum_{s,a} \delta(s)\, \pi(a \mid s)\, p(s' \mid s, a) - \delta(s') \Big).
\end{align*}
$$

Let's look at the conditions $\nabla \mathcal{L} = 0$ one variable type at a
time.<a href="/blog/downloads/value-functions/test_value_functions.py#test_lagrangian_gradients" title="test_lagrangian_gradients" class="verified" target="_blank">✓</a>

**Multipliers** ($\boldsymbol{\lambda}$): Setting the gradient with respect to the
multipliers to zero gives back the constraints,

$$
\nabla_{\! \lambda(s')} \mathcal{L} = 0
\quad\Leftrightarrow\quad
\delta(s') = b(s') + \gamma \sum_{s,a} \delta(s)\, \pi(a \mid s)\, p(s' \mid s, a).
$$

So $\boldsymbol{\delta}$ must be the occupancy measure of $\pi$, which we'll call
$\boldsymbol{\delta}_\pi$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_forward_pass_is_occupancy" title="test_forward_pass_is_occupancy" class="verified" target="_blank">✓</a>
This is the *forward pass*: it computes the intermediate variables from the
inputs. In vector form, it's the linear system
$(\mathbf{I} - \gamma \mathbf{P}_\pi^\top)\, \boldsymbol{\delta} = \mathbf{b}$.

**Intermediate variables** ($\boldsymbol{\delta}$): Setting the gradient with respect to the
intermediate variables to zero tells us what to do with the multipliers.

$$
\begin{align*}
0 &= \nabla_{\! \delta(s)} \mathcal{L} \\
&= \sum_a \pi(a \mid s) \Big( r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, \lambda(s') \Big) - \lambda(s) \\
&\Updownarrow \\
\lambda(s) &= \sum_a \pi(a \mid s) \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s, a)\, \lambda(s') \right)
\end{align*}
$$

*Key observation*: The last equation should look very familiar. It is
*exactly* the Bellman equation! Its unique solution is $\boldsymbol{\lambda} =
\mathbf{v}_\pi$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_backward_pass_is_policy_evaluation" title="test_backward_pass_is_policy_evaluation" class="verified" target="_blank">✓</a>
Policy evaluation is the *backward pass*: it propagates credit from the rewards
back to the states that lead to them. In vector form, it's the linear system
$(\mathbf{I} - \gamma \mathbf{P}_\pi)\, \boldsymbol{\lambda} = \mathbf{r}_\pi$, where $r_\pi(s) = \sum_a \pi(a \mid s)
r(s,a)$. Notice the transpose: the forward pass pushes probability mass forward
along transitions ($\mathbf{P}_\pi^\top$), and the backward pass pulls credit backward
along the same transitions ($\mathbf{P}_\pi$).

**In vector notation.** For a fixed policy, the whole story fits in a few
lines. Collect the restart masses $b(s) = (1-\gamma)\, p_0(s)$ into the vector $\mathbf{b}$,
the expected reward in each state into $\mathbf{r}_\pi$, and the transition probabilities
into the matrix $\mathbf{P}_\pi$. The Lagrangian is

$$
\mathcal{L}(\boldsymbol{\delta}, \boldsymbol{\lambda}) = \boldsymbol{\delta}^\top \mathbf{r}_\pi + \boldsymbol{\lambda}^\top \left( \mathbf{b} + \gamma \mathbf{P}_\pi^\top \boldsymbol{\delta} - \boldsymbol{\delta} \right),
$$

and its two blocks of conditions are the forward pass and the backward pass,<a href="/blog/downloads/value-functions/test_value_functions.py#test_vector_form" title="test_vector_form" class="verified" target="_blank">✓</a>

$$
\begin{align*}
\nabla_{\!\boldsymbol{\lambda}} \mathcal{L} = \mathbf{b} + \gamma \mathbf{P}_\pi^\top \boldsymbol{\delta} - \boldsymbol{\delta} = 0
\quad&\Leftrightarrow\quad \boldsymbol{\delta} = (\mathbf{I} - \gamma \mathbf{P}_\pi^\top)^{-1}\, \mathbf{b}, \\
\nabla_{\!\boldsymbol{\delta}} \mathcal{L} = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \boldsymbol{\lambda} - \boldsymbol{\lambda} = 0
\quad&\Leftrightarrow\quad \boldsymbol{\lambda} = (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}\, \mathbf{r}_\pi.
\end{align*}
$$

The transpose comes from the one term that couples the two blocks,
$\gamma\, \boldsymbol{\lambda}^\top \mathbf{P}_\pi^\top \boldsymbol{\delta} = \gamma\, \boldsymbol{\delta}^\top \mathbf{P}_\pi \boldsymbol{\lambda}$:
differentiating it with respect to $\boldsymbol{\lambda}$ gives $\gamma \mathbf{P}_\pi^\top \boldsymbol{\delta}$, and
with respect to $\boldsymbol{\delta}$ gives $\gamma \mathbf{P}_\pi \boldsymbol{\lambda}$.

Also notice what's missing: $\boldsymbol{\delta}$ dropped out. The Lagrangian is linear in
$\boldsymbol{\delta}$, so the multipliers don't depend on where the policy actually goes. We
can evaluate a policy in states that it never visits. That's why the value
function is a function of *every* state.

**Input variables** ($\pi$): Here's where it pays off. The gradient with
respect to the policy is

$$
\nabla_{\! \pi(a \mid s)} \mathcal{L}
= \delta(s) \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, \lambda(s') \right),
$$

which, once the forward and backward passes have set $\boldsymbol{\delta} = \boldsymbol{\delta}_\pi$ and
$\boldsymbol{\lambda} = \mathbf{v}_\pi$, is $\delta_\pi(s)\, Q_\pi(s,a)$. Better yet, at that point,
the gradient of the Lagrangian is the gradient of the function that we actually
care about:

<div class="theorem" markdown="1">

**Proposition (policy gradient theorem):** For any policy $\pi$,<a href="/blog/downloads/value-functions/test_value_functions.py#test_policy_gradient_theorem" title="test_policy_gradient_theorem" class="verified" target="_blank">✓</a>

$$
\frac{\partial J(\pi)}{\partial \pi(a \mid s)}
= \nabla_{\! \pi(a \mid s)} \mathcal{L}(\pi, \boldsymbol{\delta}_\pi, \mathbf{v}_\pi)
= \delta_\pi(s)\, Q_\pi(s,a).
$$

<details class="derivation" markdown="1">
<summary>Proof</summary>

Since $\boldsymbol{\delta}_\pi$ satisfies the constraints, the second term of the Lagrangian
is zero, so $J(\pi) = \mathcal{L}(\pi, \boldsymbol{\delta}_\pi, \boldsymbol{\lambda})$ for *any*
$\boldsymbol{\lambda}$. Differentiate both sides with respect to $\pi$, remembering that
$\boldsymbol{\delta}_\pi$ depends on $\pi$ (by the
[implicit function theorem](https://en.wikipedia.org/wiki/Implicit_function_theorem),
because $\mathbf{I} - \gamma \mathbf{P}_\pi^\top$ is invertible):

$$
\frac{\partial J(\pi)}{\partial \pi(a \mid s)}
= \nabla_{\! \pi(a \mid s)} \mathcal{L}
+ \sum_{s''} \nabla_{\! \delta(s'')} \mathcal{L} \cdot \frac{\partial \delta_\pi(s'')}{\partial \pi(a \mid s)}.
$$

The second term is the annoying one: it needs the derivative of the occupancy
measure with respect to the policy. But we get to choose $\boldsymbol{\lambda}$, and
choosing $\boldsymbol{\lambda} = \mathbf{v}_\pi$ makes $\nabla_{\boldsymbol{\delta}} \mathcal{L} = 0$, so the
annoying term vanishes. What's left is the first term, which we computed above:
$\delta_\pi(s)\, Q_\pi(s,a)$. <span class="qed">$\blacksquare$</span>

</details>

</div>

That's the whole proof. Compare it with the usual proof, which unrolls the
Bellman equation and pushes the derivative through an infinite sum. The
Lagrangian version says *why* $Q_\pi$ shows up: it's assembled from the
multipliers of the constraints that the policy feeds into.

For a parameterized policy $\pi_\theta$, the chain rule finishes the job,

$$
\begin{align*}
\nabla_\theta J
&= \sum_{s,a} \delta_\pi(s)\, Q_\pi(s,a)\, \nabla_\theta \pi_\theta(a \mid s) \\
&= \mathbb{E}_{s \sim \delta_\pi,\, a \sim \pi}\left[ Q_\pi(s,a)\, \nabla_\theta \log \pi_\theta(a \mid s) \right],
\end{align*}
$$

which is the usual
[likelihood-ratio form](https://timvieira.github.io/blog/the-likelihood-ratio-gradient/).
For a softmax policy, $\pi_\theta(a \mid s) \propto \exp \theta(s,a)$, it's
$\delta_\pi(s)\, \pi(a \mid s)\, A_\pi(s,a)$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_softmax_policy_gradient" title="test_softmax_policy_gradient" class="verified" target="_blank">✓</a>

*Where's the advantage?* The constraint has more than one correct way to write
it. Since $\sum_a \pi(a \mid s) = 1$, we could have written its left-hand side
as $\sum_{a} \delta(s')\, \pi(a \mid s')$ instead of $\delta(s')$. That
Lagrangian has the same multipliers, but its gradient with respect to the
policy is $\delta_\pi(s)\, A_\pi(s,a)$ instead of $\delta_\pi(s)\,
Q_\pi(s,a)$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_equivalent_constraint_gives_advantage" title="test_equivalent_constraint_gives_advantage" class="verified" target="_blank">✓</a>
The two differ by $\delta_\pi(s)\, V_\pi(s)$, which is the same for every
action, so it's invisible to any change of the policy that keeps it a
distribution. In other words, the advantage form of the policy gradient, with its
baseline of $\mathbf{v}_\pi$, comes from a choice about how to write down the
constraint.

#### What Does the Multiplier Mean?

The textbook interpretation of a Lagrange multiplier is a *shadow price*: how
much the optimal objective would improve if the constraint were loosened a
little. Here, the thing we can loosen is $b(s)$,
the probability mass that enters state $s$ by restarting.

<div class="theorem" markdown="1">

**Proposition:** Let $J_\pi(\mathbf{b}) = \sum_{s,a} \delta(s)\,\pi(a \mid s)\, r(s,a)$
where $\boldsymbol{\delta}$ solves the balance equations with right-hand side $\mathbf{b}$. Then
$\nabla_{\mathbf{b}} J_\pi = \mathbf{v}_\pi$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_value_is_shadow_price" title="test_value_is_shadow_price" class="verified" target="_blank">✓</a>

<details class="derivation" markdown="1">
<summary>Proof</summary>

$$
J_\pi(\mathbf{b}) = \mathbf{r}_\pi^\top (\mathbf{I} - \gamma \mathbf{P}_\pi^\top)^{-1} \mathbf{b}
= \left( (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \mathbf{r}_\pi \right)^\top \mathbf{b}
= \mathbf{v}_\pi^\top \mathbf{b},
$$

which is linear in $\mathbf{b}$ with gradient $\mathbf{v}_\pi$. <span class="qed">$\blacksquare$</span>

</details>

</div>

So $V_\pi(s)$ is how much the return goes up if a little extra probability mass
shows up in state $s$. That's precisely the informal meaning of "the value of
being in state $s$," but now it's a *derivative*, not a definition.


## The Optimal Value Function Is the Optimal Multiplier

So far, the policy has been fixed. What about optimizing it? Let's put $\pi$
back in as a decision variable, along with its constraints, $\pi(a \mid s) \ge
0$ and $\sum_a \pi(a \mid s) = 1$. As written, the problem is not convex: the
constraints multiply $\boldsymbol{\delta}$ by $\pi$. But there's a classic trick (Manne,
1960). Change variables to the joint state–action frequencies,
$\mu(s,a) = \delta(s)\, \pi(a \mid s)$. Everything becomes linear:

$$
\begin{align*}
\underset{\mu \ge 0}{\text{max}}\ & \sum_{s,a} \mu(s,a)\, r(s,a) \\
\text{s.t.} \quad
\sum_a \mu(s',a) &= b(s') + \gamma \sum_{s,a} \mu(s,a)\, p(s' \mid s, a) \quad \forall s' 
\end{align*}
$$

We can recover the original variables from a solution:
$\delta(s) = \sum_a \mu(s,a)$ and $\pi(a \mid s) = \mu(s,a)/\delta(s)$.
The sum-to-one constraint on $\pi$ is automatic.

The Lagrangian now has two kinds of multipliers: $\lambda(s')$ for the balance
equations, as before, and $\eta(s,a) \ge 0$ for the nonnegativity constraints,

$$
\begin{align*}
& \mathcal{L}(\mu, \boldsymbol{\lambda}, \eta) = \sum_{s,a} \mu(s,a)\, r(s,a) \\
& \quad + \sum_{s'} \lambda(s') \Big( b(s') + \gamma \sum_{s,a} \mu(s,a)\, p(s' \mid s, a) - \sum_a \mu(s',a) \Big) \\
& \quad + \sum_{s,a} \eta(s,a)\, \mu(s,a).
\end{align*}
$$

Setting $\nabla_{\mu(s,a)} \mathcal{L} = 0$ and solving for the slack gives

$$
\eta(s,a) = \lambda(s) - \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, \lambda(s') \right).
$$

The requirement that $\eta \ge 0$ turns this into a family of inequalities,
which are precisely the constraints of the dual linear program,

$$
\begin{align*}
\underset{\boldsymbol{\lambda}}{\text{min}}\ & \sum_{s} b(s)\, \lambda(s) \\
\text{s.t.} \quad
\lambda(s) &\ge r(s,a) + \gamma \sum_{s'} p(s' \mid s, a)\, \lambda(s') \quad \forall s, a
\end{align*}
$$

Here's the punchline.

<div class="theorem" markdown="1">

**Proposition:** Suppose $p_0(s) > 0$ for every state. Then the dual linear
program has the unique solution $\boldsymbol{\lambda}^* = \mathbf{v}^*$, the optimal value
function.<a href="/blog/downloads/value-functions/test_value_functions.py#test_lp_multipliers_are_optimal_values" title="test_lp_multipliers_are_optimal_values" class="verified" target="_blank">✓</a> Moreover, at the optimum,

* the slack is the negated optimal advantage, $\eta^*(s,a) = -A^*(s,a) \ge 0$;
* complementary slackness, $\mu^*(s,a)\, \eta^*(s,a) = 0$, says that an
  optimal policy only takes actions with zero advantage, i.e., it is greedy
  with respect to $Q^*$, and then the constraints that hold with equality give
  the Bellman optimality equation, $V^*(s) = \max_a Q^*(s,a)$;
* there is no duality gap: $J(\pi^*) = \sum_s b(s)\, V^*(s)$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

Write $T$ for the Bellman optimality operator,

$$
(T\boldsymbol{\lambda})(s) = \max_a \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, \lambda(s') \right).
$$

 The dual constraints
say $\boldsymbol{\lambda} \ge T\boldsymbol{\lambda}$. The operator $T$ is monotone ($\boldsymbol{\lambda} \ge \boldsymbol{\lambda}'$
implies $T\boldsymbol{\lambda} \ge T\boldsymbol{\lambda}'$) and a $\gamma$-contraction whose fixed point
is $\mathbf{v}^*$. So any feasible $\boldsymbol{\lambda}$ satisfies $\boldsymbol{\lambda} \ge T\boldsymbol{\lambda} \ge
T^2\boldsymbol{\lambda} \ge \cdots \to \mathbf{v}^*$, i.e., $\boldsymbol{\lambda} \ge \mathbf{v}^*$. Since $\mathbf{b} > 0$, the
objective $\mathbf{b}^\top \boldsymbol{\lambda} \ge \mathbf{b}^\top \mathbf{v}^*$, with equality only if $\boldsymbol{\lambda} =
\mathbf{v}^*$. And $\mathbf{v}^*$ is feasible, since $\mathbf{v}^* = T\mathbf{v}^*$. So $\mathbf{v}^*$ is the unique
solution.

The rest is standard linear programming duality. Both programs are feasible and
bounded, so there is no gap, and the KKT conditions hold:<a href="/blog/downloads/value-functions/test_value_functions.py#test_kkt_at_optimum" title="test_kkt_at_optimum" class="verified" target="_blank">✓</a>
stationarity gave us $\eta^*(s,a) = V^*(s) - Q^*(s,a)$, and complementary slackness says that
$\mu^*(s,a) > 0$ only where $Q^*(s,a) = V^*(s)$.
<span class="qed">$\blacksquare$</span>

</details>

</div>

If some states have $p_0(s) = 0$, the dual solution need not be unique, but
$\mathbf{v}^*$ is still one of its solutions.

**A picture.** With two states, every candidate value function is a point in
the plane, so we can see both programs at once. The figure below uses a
two-state, two-action MDP from Dadashi et al. (2019). The gray region is the
*value polytope*: the set of $\mathbf{v}_\pi$ over all stochastic policies $\pi$.
The blue region is the dual feasible set: the multipliers $\boldsymbol{\lambda}$ that satisfy every dual constraint.
Each of the four lines is one dual constraint, labeled by its state-action
pair.

The two regions touch at exactly one point, the star, $\mathbf{v}^*$. Every value
function is below it and every feasible multiplier is above it, which is weak
duality in coordinates: $J(\pi) = \mathbf{b}^\top \mathbf{v}_\pi \le \mathbf{b}^\top \mathbf{v}^* \le \mathbf{b}^\top
\boldsymbol{\lambda}$.<a href="/blog/downloads/value-functions/test_value_functions.py#test_value_polytope_and_dual_region" title="test_value_polytope_and_dual_region" class="verified" target="_blank">✓</a>
The dotted line is the level set $\mathbf{b}^\top \boldsymbol{\lambda} = J^*$: it supports both
regions at $\mathbf{v}^*$, and that is strong duality. The two regions also share their
walls. Dadashi et al. showed that policies that agree in every state but one
trace out a line segment. In fact, a policy that always plays $a$ in state $s$
has its value function on the line where the dual constraint for $(s, a)$
holds with equality: the constraint is tight because $V_\pi(s) = Q_\pi(s,a)$.
At $\mathbf{v}^*$, the tight lines are the actions the optimal policy takes and the
loose ones have slack $\eta^* = -A^* > 0$, which is complementary slackness.

Hover over (or tap) a line to see its constraint and its edge of the polytope.
Move the sliders to change the policy, drag the diamond to move $\boldsymbol{\lambda}$
around, or run policy iteration, which hops between corners of the polytope
until it reaches $\mathbf{v}^*$.

<div id="vf-polytope"><img src="/blog/images/value-functions-polytope.png" alt="The value polytope and the dual feasible region of a two-state MDP" style="max-width:100%"></div>
<script src="/blog/downloads/value-functions/polytope.js"></script>

So, the optimal value function is not just the expected return of the optimal
policy. It's the vector of prices on the balance constraints. The Bellman
optimality equation is not just a recursive identity. It's dual feasibility
plus complementary slackness.

#### Policy Iteration Is Block-Coordinate Ascent

Policy iteration is a particular strategy for optimizing the Lagrangian:
block-coordinate steps that solve exactly for the intermediate variables, then
for the multipliers, and then for the policy:

1. Solve $\nabla_{\boldsymbol{\lambda}} \mathcal{L} = 0$ for $\boldsymbol{\delta}$: $\boldsymbol{\delta} = \boldsymbol{\delta}_\pi$.
2. Solve $\nabla_{\boldsymbol{\delta}} \mathcal{L} = 0$ for $\boldsymbol{\lambda}$: $\boldsymbol{\lambda} = \mathbf{v}_\pi$ (policy evaluation).
3. Maximize $\mathcal{L}$ over policies with $\boldsymbol{\delta}$ and $\boldsymbol{\lambda}$ held fixed.
   $\mathcal{L}$ is linear in $\pi(\cdot \mid s)$ with coefficients
   $\delta(s)\, Q_\pi(s,a)$, so the maximizer puts all its mass on $\arg\max_a
   Q_\pi(s,a)$ (policy improvement).

Notice that $\delta(s) \ge 0$ doesn't change which action wins step 3, so
policy iteration can skip step 1 entirely. That's why you never see occupancy
measures in policy iteration: they're there, but their only job is to scale
the gradient, and greedy steps don't care about scale. The steps reach the
optimum of the linear program, and $J$ never decreases along the way (that's
the policy improvement theorem).<a href="/blog/downloads/value-functions/test_value_functions.py#test_policy_iteration_is_block_coordinate" title="test_policy_iteration_is_block_coordinate" class="verified" target="_blank">✓</a>

Policy *gradient* methods make the same two solves, then take a gradient step
on the policy instead of maximizing.


<div id="vf-generalizations"></div>
### Generalizations

**Average reward.** For the average reward criterion, drop $\gamma$ and $\mathbf{b}$
from the balance equations. Now the balance equations no longer pin down the
total mass, so we have to add the constraint $\sum_{s,a} \mu(s,a) = 1$, and it
gets its own multiplier, $g$. At the optimum, $g$ is the optimal average
reward, and the balance multipliers $h$ satisfy the average-reward Bellman
equation,<a href="/blog/downloads/value-functions/test_value_functions.py#test_average_reward_multiplier_is_gain" title="test_average_reward_multiplier_is_gain" class="verified" target="_blank">✓</a>

$$
g + h(s) = \max_a \left( r(s,a) + \sum_{s'} p(s' \mid s,a)\, h(s') \right).
$$

I always found the extra $g$ in the average-reward Bellman equation a bit
mysterious. It's just the multiplier on the normalization constraint that the
discounted case gets for free.

In fact, the discounted objective is itself an average reward: $J(\pi) =
\sum_{s,a} \delta_\pi(s)\, \pi(a \mid s)\, r(s,a)$ is the long-run average
reward per step of the restart process from earlier, the one that jumps back
to $p_0$ with probability $1-\gamma$ at every
step.<a href="/blog/downloads/value-functions/test_value_functions.py#test_occupancy_is_restart_stationary" title="test_occupancy_is_restart_stationary" class="verified" target="_blank">✓</a>
The discounted balance equations are that process's stationarity conditions
with the normalization already folded in: the restart term $(1-\gamma)\,
p_0(s') \sum_s \delta(s)$ becomes $b(s')$ once the total mass is one.

**Entropy regularization.** Add $\tau$ times the policy's entropy, weighted by
the occupancy measure, to the objective: $-\tau \sum_{s,a} \mu(s,a) \log
\pi(a \mid s)$, which is concave in $\mu$. The same derivation goes through
with one extra term. Setting $\nabla_{\mu(s,a)} \mathcal{L} = 0$ gives
$\tau \log \pi(a \mid s) = Q(s,a) - \lambda(s)$, so the policy is a softmax of
$Q/\tau$, and its normalization forces $\lambda(s) = \tau \log \sum_a \exp\left(
Q(s,a) / \tau \right)$, the "soft" Bellman equation.<a href="/blog/downloads/value-functions/test_value_functions.py#test_entropy_regularized" title="test_entropy_regularized" class="verified" target="_blank">✓</a>
[Neu, Jonsson, and Gómez (2017)](https://arxiv.org/abs/1705.07798) work out the
general version of this story.

**Other dynamic programs.** Nothing here was specific to reinforcement
learning. Any dynamic program that computes a total over paths has a
"value function," and it's what backpropagation computes when you run it on the
program that computes the total.
For example, the backward algorithm for HMMs and the outside algorithm for
grammars are backprop applied to the forward and inside algorithms
([Eisner, 2016](https://www.cs.jhu.edu/~jason/papers/eisner.spnlp16.pdf)).

**Function approximation.** Restricting the multipliers to a linear family,
$\boldsymbol{\lambda} = \boldsymbol{\Phi} \mathbf{w}$, gives the approximate linear programming approach to
dynamic programming
([de Farias and Van Roy, 2003](https://doi.org/10.1287/opre.51.6.850.24925)).
More generally, a learned critic is a learned *approximation of the
multipliers*. The analogy also runs in the other direction: approximating
backprop's intermediate gradients with a learned function is what "synthetic
gradients" do
([Jaderberg et al., 2017](https://arxiv.org/abs/1608.05343)). I suspect that
the two literatures have more to teach each other.


### Other Methods for Optimization?

Nothing forces us to use the block-coordinate strategy. The
Lagrangian of the linear program is a saddle-point problem,
$\max_{\mu \ge 0} \min_{\boldsymbol{\lambda}} \mathcal{L}(\mu, \boldsymbol{\lambda})$, and we can attack it
with any saddle-point method, e.g., gradient descent–ascent, extragradient, or
ADMM. This gives a game-theoretic view of actor–critic methods, in which a
"weighted actor" $\mu$ plays against a "dual critic" $\boldsymbol{\lambda}$, with no
separate policy-evaluation phase. Dai et al.
([2018a](https://arxiv.org/abs/1712.10282), [2018b](https://arxiv.org/abs/1712.10285))
develop algorithms along these lines, and
[Nachum and Dai (2020)](https://arxiv.org/abs/2001.01866) survey the broader
family of duality-based methods for RL.

A word of caution: the naive versions of these saddle-point methods that I
tried converged far more slowly than policy iteration on small tabular
problems. Saddle-point problems are less forgiving than minimization, and
exact policy evaluation is a really good block-coordinate step when you can
afford it. The interesting cases are the ones where you can't.


## Summary

The value function does not have to be introduced as a definition.

* It's a vector of Lagrange multipliers, one for each balance equation in a
  formulation of policy search where the occupancy measure is an intermediate
  variable.

* The Bellman equation is the condition $\nabla_{\boldsymbol{\delta}} \mathcal{L} = 0$, and
  policy evaluation is the backward pass. The forward and backward passes are
  linear systems with transposed matrices, because the constraints are cyclic.

* The policy gradient theorem is the Lagrangian's gradient with respect to the
  policy, once the forward and backward passes have run.

* The optimal value function is the solution of the dual linear program, the
  advantage is the (negated) dual slack, and policy iteration is a
  block-coordinate method for the Lagrangian.


## Further Reading

The linear programming formulation of MDPs is old, and its dual is in every
operations research textbook. What I think is underappreciated is that the dual
variables are the *same* value functions that the rest of RL uses for
everything else.

> Alan S. Manne. (1960)
> Linear Programming and Sequential Decisions. *Management Science*, 6(3), 259–267.

> Martin L. Puterman. (1994)
> *Markov Decision Processes: Discrete Stochastic Dynamic Programming.* Chapter 6.

Wang et al. study the primal side of this story in depth, developing dynamic
programming algorithms that work with occupancy measures instead of value
functions.

> Tao Wang, Daniel Lizotte, Michael Bowling, and Dale Schuurmans. (2008)
> [Dual Representations for Dynamic Programming](https://webdocs.cs.ualberta.ca/~dale/papers/dualdp.pdf).

The value polytope in the figure, and the fact that its walls are made of
line segments, are from Dadashi et al.

> Robert Dadashi, Adrien Ali Taïga, Nicolas Le Roux, Dale Schuurmans, and Marc G. Bellemare. (2019)
> [The Value Function Polytope in Reinforcement Learning](https://arxiv.org/abs/1901.11524). *ICML*.

In continuous-time optimal control, the analogous story is Pontryagin's
maximum principle, where the multipliers are called *costates*. Ben Recht has a
great post on the connection to backprop.

> Ben Recht. (2016)
> [Mates of Costate](http://www.argmin.net/2016/05/18/mates-of-costate/).

The same method of Lagrange multipliers also explains backpropagation, which I
wrote about in an earlier post.

> Tim Vieira. (2017)
> [Backprop Is Not Just the Chain Rule](https://timvieira.github.io/blog/backprop-is-not-just-the-chain-rule/).


## Code

I have coded up and tested every claim in this post. The code only needs numpy
and scipy:
[test_value_functions.py](/blog/downloads/value-functions/test_value_functions.py).
Here's the heart of it: the Lagrangian's gradients, and the check that the
gradient with respect to the policy, at the solutions of the forward and
backward passes, is the policy gradient.

```python
def grad_L(self, pi, delta, lam):
    "Gradients of the Lagrangian with respect to (pi, delta, lambda)."
    γ = self.gamma
    Qlam = self.r + γ * self.P @ lam                  # one-step lookahead with lambda
    d_pi = delta[:, None] * Qlam                      # the gradient for the policy
    d_delta = np.einsum('sa,sa->s', pi, Qlam) - lam   # = 0  <=>  lam = V_pi     (backward pass)
    d_lam = self.constraint(pi, delta)                # = 0  <=>  delta = delta_pi (forward pass)
    return d_pi, d_delta, d_lam

def test_policy_gradient_theorem():
    "At delta = delta_pi and lambda = V_pi:  dJ/dpi(a|s) = dL/dpi(a|s) = delta_pi(s) Q_pi(s,a)."
    M = MDP()
    pi = M.random_policy()
    d, V = M.occupancy(pi), M.V(pi)
    d_pi = M.grad_L(pi, d, V)[0]
    assert np.allclose(d_pi, d[:, None] * M.Q(pi))
    assert np.allclose(d_pi, fd_grad(M.J, pi), atol=1e-8)      # the total derivative of J
```
