title: Bandit Feedback: Fill in the Blanks
date: 2017-11-30
comments: true
tags: counterfactual-reasoning, importance-sampling, machine-learning, RL
status: draft
ai: true

You take an action, and you see its reward. You never find out what the other actions would have paid. This is called *bandit feedback*.

It would be a lot easier to learn if we could see the reward of every action. So let's fill in the blanks: make up a reward for each action, in a way that's right on average, and then pretend that we saw them all.

Say that each action $a$ has a reward, $r_a$, and that we take it with probability $p_a$. We draw one action, $A \sim p$, and see its reward, $r_A$. The simplest thing to do is to fill in a zero for every action that we didn't take, and scale up the one that we did:

$$
\widehat{r}_a(A) = \frac{r_a}{p_a} \, 1[A = a]
$$

This is right on average, for every action $a$ that we might have taken ($p_a > 0$).<footnote>This is the Horvitz–Thompson estimator, for a sample of just one action. It comes up in several posts on this blog: [Estimating Means in a Finite Universe](/blog/estimating-means-in-a-finite-universe/), [Better Sampling with Replacement](/blog/better-sampling-with-replacement/), and [Importance Sampling with Auxiliary Randomness](/blog/importance-sampling-with-auxiliary-randomness/).</footnote> We only see its reward a $p_a$ fraction of the time, so when we do, we count it $1/p_a$ times:

$$
\mathbb{E}_{A \sim p}\left[ \widehat{r}_a(A) \right] = p_a \cdot \frac{r_a}{p_a} = r_a
$$

Now we can pretend that we saw every reward. For example, say that the policy $p$ has parameters $\theta$, and we want to improve its expected reward. If we knew all of the rewards, the gradient would be a sum over actions:

$$
\nabla_\theta \, \mathbb{E}_{A \sim p}\left[ r_A \right] = \sum_a r_a \, \nabla_\theta \, p_a
$$

We don't, so we use $\widehat{r}_a(A)$ in place of $r_a$. The sum is linear in the rewards, so the result is still right on average. And, since it's zero for every action except the one that we took, only one term is left:

$$
\sum_a \widehat{r}_a(A) \, \nabla_\theta \, p_a = \frac{r_A}{p_A} \, \nabla_\theta \, p_A = r_A \, \nabla_\theta \log p_A
$$

This is REINFORCE ([Williams, 1992](https://doi.org/10.1007/BF00992696)). It's what you get when you fill in the blanks with zeros.

Zero is a strange guess for a reward that we didn't see. Suppose that we have a better one, $c_a$, for each action. It could be a model's prediction, or just the average reward so far. Then, we fill in the guess everywhere, and correct it at the action that we took:

$$
\widehat{r}_a(A) = c_a + \frac{r_a - c_a}{p_a} \, 1[A = a]
$$

This is still right on average, for every action, *no matter how bad the guess is*:

$$
\mathbb{E}_{A \sim p}\left[ \widehat{r}_a(A) \right] = c_a + p_a \cdot \frac{r_a - c_a}{p_a} = r_a
$$

The only rule is that we have to make the guess before we see which action we took. A good guess makes the correction small, so dividing it by a small $p_A$ does less damage. The zeros from before are the special case $c_a = 0$.

**The same guess for every action.** Suppose that our guess is a constant, $c_a = b$. Plug it into the gradient:

$$
\sum_a \widehat{r}_a(A) \, \nabla_\theta \, p_a
= b \underbrace{\sum_a \nabla_\theta \, p_a}_{=\,0} + \frac{r_A - b}{p_A} \, \nabla_\theta \, p_A
= \left( r_A - b \right) \nabla_\theta \log p_A
$$

This is REINFORCE with a baseline. The first term vanishes because the probabilities always sum to one, so their gradients sum to zero. In other words, adding a constant to all of the rewards doesn't change the gradient.<footnote>This leads to an easy mistake: fill in the zeros first, and subtract the baseline at the end, $\frac{r_a}{p_a} \, 1[A = a] - b$. It looks like a baseline, but it's only a constant shift, so it does nothing. Nothing crashes, and the gradient is still right on average, but it's just as noisy as before. Subtract the baseline *before* dividing by $p_a$.</footnote>

So a baseline is a guess at the rewards that we didn't see.

**A different guess for each action.** Now let the guess depend on the action. This is known as an *action-dependent baseline*. Plug it into the gradient again:

$$
\sum_a \widehat{r}_a(A) \, \nabla_\theta \, p_a
= \underbrace{\sum_a c_a \, \nabla_\theta \, p_a}_{\text{not zero!}} + \left( r_A - c_A \right) \nabla_\theta \log p_A
$$

The second term looks just like REINFORCE with a baseline, so it's tempting to stop there. But the first term no longer vanishes, and if we leave it out, the gradient is wrong, even on average.

The first term is the gradient that we would get if our guesses were the truth. The second term corrects it, using the one reward that we actually saw.

**Isn't that sum expensive?** It can be, but it only costs computation, not data. We know $p$, and we made up $c$, so we can evaluate every term without trying a single action.

If there are too many actions to sum over, we can estimate the first term by sampling. Draw some imaginary actions from $p$, and score them with our guess instead of the real reward:

$$
\sum_a c_a \, \nabla_\theta \, p_a \approx \frac{1}{K} \sum_{k=1}^K c_{A_k} \, \nabla_\theta \log p_{A_k}, \qquad A_1, \ldots, A_K \overset{\text{i.i.d.}}{\sim} p
$$

This adds some noise, but imaginary actions are usually a lot cheaper than real ones, so we can take many of them.

**How much does a good guess help?** Let's try a tiny example, with three actions. Our policy is a softmax, and we want the gradient with respect to its logits. Our guesses have the actions in the right order, but two of them are off by one:

| Action | 1 | 2 | 3 |
|---|---|---|---|
| Probability, $p_a$ | 0.5 | 0.3 | 0.2 |
| Reward, $r_a$ | 5 | 7 | 9 |
| Guess, $c_a$ | 6 | 7 | 8 |

Everything is small enough to work out exactly:

| How we fill in the blanks | Gradient, on average | Variance | Samples needed |
|---|---|---|---|
| Zeros | $(-0.70, 0.18, 0.52)$ | 31.3 | 167 |
| The average reward, 6.4 | $(-0.70, 0.18, 0.52)$ | 0.99 | 5.3 |
| A guess for each action | $(-0.70, 0.18, 0.52)$ | 0.19 | 1 |
| Same, without the first term | $(-0.35, 0.09, 0.26)$ | 0.19 | never gets there |

The first three are all right on average, but with zeros, we need 167 samples to be as accurate as a single sample with our guesses. The last one is just as quiet, but it's wrong: here, it's only half of the gradient, no matter how many samples we take.

**From bandits to reinforcement learning.** In reinforcement learning, we make a sequence of decisions. At each step, we're in a state $s$, and we pick an action from the policy, $A \sim \pi(\cdot \mid s)$. Each step is a bandit problem of its own: we see how things turned out after the action that we took, and never find out about the others.

So we do the same thing at every step, with $p_a = \pi(a \mid s)$. The reward of an action becomes $r_a = q(s, a)$, the total reward that we expect from there on. We don't see that either, but we do see $\widehat{Q}$, the total reward that we actually got, which is right on average. That's good enough, so we use it in place of the reward:

$$
\widehat{r}_a(A, \widehat{Q}) = c_a + \frac{\widehat{Q} - c_a}{p_a} \, 1[A = a]
$$

Our guess, $c_a$, can depend on the state, too. Everything that we said before still holds. The policy gradient just adds up these bandit gradients over the steps.

For more on learning from rewards that we didn't see, see [Counterfactual Reasoning and Learning from Logged Data](/blog/counterfactual-reasoning-and-learning-from-logged-data/).
