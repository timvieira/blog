title: Learning from Bandit Feedback
date: 2017-11-30
comments: true
tags: counterfactual-reasoning, importance-sampling, machine-learning, RL
status: draft

You take an action, and you see its reward. You never find out what the other actions would have paid. This is called *bandit feedback*.

It would be a lot easier to learn if we could see the reward of every action. So let's fill in the blanks: make up a reward for each action, in a way that's right on average, and then pretend that we saw them all.

Say that we picked our action at random, $A \sim p$, and saw its reward, $r(A)$. The simplest thing to do is to fill in a zero for every action that we didn't take, and scale up the one that we did:

$$
\hat{r}(a) = \frac{r(A)}{p(A)} \, \mathbb{1}[A = a]
$$

This is right on average, for every action $a$ that we might have taken ($p(a) > 0$). We only see its reward a $p(a)$ fraction of the time, so when we do, we count it $1/p(a)$ times:

$$
\mathbb{E}_{A \sim p}\left[ \hat{r}(a) \right] = p(a) \cdot \frac{r(a)}{p(a)} = r(a)
$$

Now we can pretend that we saw every reward. For example, say that the policy $p$ has parameters $\theta$, and we want to improve its expected reward. If we knew all of the rewards, the gradient would be a sum over actions:

$$
\nabla_\theta \, \mathbb{E}_{A \sim p}\left[ r(A) \right] = \sum_a r(a) \, \nabla_\theta \, p(a)
$$

We don't, so we use $\hat{r}$ in place of $r$. The sum is linear in the rewards, so the result is still right on average. And, since $\hat{r}$ is zero everywhere except at the action that we took, only one term is left:

$$
\sum_a \hat{r}(a) \, \nabla_\theta \, p(a) = \frac{r(A)}{p(A)} \, \nabla_\theta \, p(A) = r(A) \, \nabla_\theta \log p(A)
$$

This is REINFORCE ([Williams, 1992](https://doi.org/10.1007/BF00992696)). It's what you get when you fill in the blanks with zeros.

Zero is a strange guess for a reward that we didn't see. Suppose that we have a better one, $c(a)$, for each action. It could be a model's prediction, or just the average reward so far. Then, we fill in the guess everywhere, and correct it at the action that we took:

$$
\hat{r}(a) = c(a) + \frac{r(A) - c(A)}{p(A)} \, \mathbb{1}[A = a]
$$

This is still right on average, for every action, *no matter how bad the guess is*:

$$
\mathbb{E}_{A \sim p}\left[ \hat{r}(a) \right] = c(a) + p(a) \cdot \frac{r(a) - c(a)}{p(a)} = r(a)
$$

The only rule is that we have to make the guess before we see which action we took. A good guess makes the correction small, so dividing it by a small $p(A)$ does less damage. The zeros from before are the special case $c(a) = 0$.

**The same guess for every action.** Suppose that our guess is a constant, $c(a) = b$. Plug it into the gradient:

$$
\sum_a \hat{r}(a) \, \nabla_\theta \, p(a)
= b \underbrace{\sum_a \nabla_\theta \, p(a)}_{=\,0} + \frac{r(A) - b}{p(A)} \, \nabla_\theta \, p(A)
= \big( r(A) - b \big) \, \nabla_\theta \log p(A)
$$

This is REINFORCE with a baseline. The first term vanishes because the probabilities always sum to one, so their gradients sum to zero. In other words, adding a constant to all of the rewards doesn't change the gradient.<footnote>This leads to an easy mistake: fill in the zeros first, and subtract the baseline at the end, $\frac{r(A)}{p(A)} \, \mathbb{1}[A = a] - b$. It looks like a baseline, but it's only a constant shift, so it does nothing. Nothing crashes, and the gradient is still right on average, but it's just as noisy as before. Subtract the baseline *before* dividing by $p(A)$.</footnote>

So a baseline is a guess at the rewards that we didn't see.

**A different guess for each action.** Now let the guess depend on the action. This is known as an *action-dependent baseline*. Plug it into the gradient again:

$$
\sum_a \hat{r}(a) \, \nabla_\theta \, p(a)
= \underbrace{\sum_a c(a) \, \nabla_\theta \, p(a)}_{\text{not zero!}} + \big( r(A) - c(A) \big) \, \nabla_\theta \log p(A)
$$

The second term looks just like REINFORCE with a baseline, so it's tempting to stop there. But the first term no longer vanishes, and if we leave it out, the gradient is wrong, even on average.

The first term is the gradient that we would get if our guesses were the truth. The second term corrects it, using the one reward that we actually saw.

**Isn't that sum expensive?** It can be, but it only costs computation, not data. We know $p$, and we made up $c$, so we can evaluate every term without trying a single action.

If there are too many actions to sum over, we can estimate the first term by sampling. Draw some imaginary actions from $p$, and score them with our guess instead of the real reward:

$$
\sum_a c(a) \, \nabla_\theta \, p(a) \approx \frac{1}{K} \sum_{k=1}^K c(A_k) \, \nabla_\theta \log p(A_k), \qquad A_1, \ldots, A_K \overset{\text{i.i.d.}}{\sim} p
$$

This adds some noise, but imaginary actions are usually a lot cheaper than real ones, so we can take many of them.

**From bandits to reinforcement learning.** In reinforcement learning, we make a sequence of decisions. At each step, we're in a state $s$, and we pick an action from the policy, $A \sim \pi(\cdot \mid s)$. Each step is a bandit problem of its own: we see how things turned out after the action that we took, and never find out about the others.

So we do the same thing at every step. The reward of an action becomes $q(s, a)$, the total reward that we expect from there on. We don't see that either, but we do see $\hat{q}$, the total reward that we actually got, which is right on average. That's good enough, so we use it in place of the reward:

$$
\hat{r}(s, a) = c(s, a) + \frac{\hat{q} - c(s, A)}{\pi(A \mid s)} \, \mathbb{1}[A = a]
$$

Everything that we said before still holds. The policy gradient just adds up these bandit gradients over the steps.

For more on learning from rewards that we didn't see, see [Counterfactual Reasoning and Learning from Logged Data](/blog/counterfactual-reasoning-and-learning-from-logged-data/).

<!-- Tim's original notes, to be worked through, start here. -->

At the heart of reinforcement learning lies the Robert Frost dilemma where an
agent finds themselves remis about a path not taken (<code>#yolo</code>). In
machine learning, this is know as bandit feedback, or learning from a partial
response (and it probably has many other names).

I have written about
[counterfactual reasoning](counterfactual-reasoning-and-learning-from-logged-data/)
before.

In this post, I'll dive into partial feedback in more depth.

It seems like people are a bit confused about "action-dependent baselines"


Action-dependent baselines are a simple application of the control-variate
technique.

$$
\hat{r}(s_t, A) = \Big( r(s_t, a_t) - c(s_t, a_t) \Big) \frac{I(A = a_t) }{ p(a_t|s_t) } + c(s_t, A)
$$

Let's get rid of the clutter to do with $t$ and $s_t$, since it does not matter
for our discussion.

$$
\hat{r}(A) = \Big( r(a) - c(a) \Big) \frac{I(A = a) }{ p(a) } + c(A)
$$

$\hat{r}$ is a function of actions we could have taken, but the action $a$ that
we actually took is fixed.


It's clear that this estimate is unbiased:

$$
\begin{eqnarray*}
\mathbb{E}\left[ \hat{r}(s_t, A) \right]
&=& \mathbb{E}\left[ \Big( r(s_t, a_t) - c(s_t, a_t) \Big) \frac{I(A = a_t) }{ p(a_t \mid s_t) } + c(s_t, A) \right] \\
&=& \mathbb{E}\left[ r(s_t, a_t)\frac{I(A = a_t) }{ p(a_t \mid s_t) } \right] - \mathbb{E}\left[ c(s_t, a_t) \frac{I(A = a_t) }{ p(a_t \mid s_t) } \right] + \mathbb{E}\left[ c(s_t, A) \right] \\
&=& \mathbb{E}\left[ r(s_t, A) \right] - \mathbb{E}\left[ c(s_t, a_t) \right] + \mathbb{E}\left[ c(s_t, A) \right] \\
&=& \mathbb{E}\left[ r(s_t, A) \right]
\end{eqnarray*}
$$

Note that when we go any use $\hat{r}$, we will marginalize over actions.

To estimate the gradient, $\mathbb{E}[r(A)] \approx \sum_{A} p(A | s_t)
\hat{r}(s_t, A) \nabla_{\theta} \log p(A | s_t)$, which is unbiased thanks to
the linearity of expectation.

To extend this to RL, simple take $r$ to be any unbiased estimate of the
action-value function, $\hat{q}_\pi(s_t, a_t)$ and $c(s, A)$ to be any correlate
thereof, including even a scalar in order to reduce variance.

The way to think about policy gradient is that it computes the gradient of the
"local risk". Where the reward is estimated by $\hat{r}(s_t, A)$. As long as the
reward estimate is unbiased, the policy gradient estimate will be unbiased.

Actually, the gradient of risk is invariant to a *scalar* shift in $\hat{r}$,
$grad(\theta, (\hat{r}(\cdot) + \Delta) = grad(\theta, \hat{r}(\cdot))$ for any
$\Delta$.

This is because of linearity of expectation.

this is because the policy is locally normalize to a give state, $\sum_a \pi( a
\mid s) = 1$ (or with an integral if $a$ is continuous).

Of course, it might be inefficient to marginalize over all actions, but
importantly there is not added sample complexity to do so (all quantities
involved are known), the only cost is computational.

Of course, it might in silly to marginalize over all actions when $\hat{r}$ is a
one-hot vector.
