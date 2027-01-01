title: Bandit Feedback: Fill in the Blanks
date: 2017-11-30
comments: true
tags: counterfactual-reasoning, importance-sampling, machine-learning, RL
status: draft
ai: true

<macros>
\newcommand{\E}{\operatorname*{\mathbb{E}}}
\newcommand{\simiid}[0]{\overset{\tiny\text{i.i.d.}}{\sim}}
\newcommand{\grad}{\nabla_{\theta}}
\newcommand{\rhat}[1]{\class{filled}{\widehat{r}_{#1}}}
\newcommand{\rew}[1]{\class{real}{r_{#1}}}
\newcommand{\guess}[1]{\class{guess}{c_{#1}}}
\newcommand{\base}{\class{guess}{b}}
\newcommand{\total}{\class{real}{\widehat{Q}}}
\newcommand{\ind}[1]{\boldsymbol{1}[#1]}
</macros>

<style>.real{color:#c81f16}.guess{color:#0d4f9e}.filled{color:#7a1fa2}</style>

You take an action, and you see its reward. You never find out what the other actions would have paid. This is called *bandit feedback*.

It would be a lot easier to learn if we could see the reward of every action. So let's fill in the blanks: make up a reward for each action, in a way that's right on average, and then pretend that we saw them all.

Say that each action $a$ has a reward, $\rew{a}$, and that we take it with probability $p_a$. We draw one action, $A \sim p$, and see its reward, $\rew{A}$. The simplest thing to do is to fill in a zero for every action that we didn't take, and scale up the one that we did:

$$
\rhat{a}(A) = \frac{\rew{a}}{p_a} \, \ind{A = a}
$$

This is right on average, for every action $a$ that we might have taken ($p_a > 0$).<footnote>This is the Horvitz–Thompson estimator, for a sample of just one action. For more on it, see [Estimating Means in a Finite Universe](/blog/estimating-means-in-a-finite-universe/) and [Better Sampling with Replacement](/blog/better-sampling-with-replacement/).</footnote> We only see its reward a $p_a$ fraction of the time, so when we do, we count it $1/p_a$ times:

$$
\E_{A \sim p}\bigl[ \rhat{a}(A) \bigr] = p_a \cdot \frac{\rew{a}}{p_a} = \rew{a}
$$

Now we can pretend that we saw every reward. For example, say that the policy $p$ has parameters $\theta$, and we want to improve its expected reward. If we knew all of the rewards, the gradient would be a sum over actions:

$$
\grad \, \E_{A \sim p}[\rew{A}] = \sum_a \rew{a} \, \grad p_a
$$

We don't, so we use $\rhat{a}(A)$ in place of $\rew{a}$. The sum is linear in the rewards, so the result is still right on average. And, since it's zero for every action except the one that we took, only one term is left:

$$
\sum_a \rhat{a}(A) \, \grad p_a = \frac{\rew{A}}{p_A} \, \grad p_A = \rew{A} \, \grad \log p_A
$$

This is REINFORCE ([Williams, 1992](https://doi.org/10.1007/BF00992696)). It's what you get when you fill in the blanks with zeros.

Zero is a strange guess for a reward that we didn't see. Suppose that we have a better one, $\guess{a}$, for each action. It could be a model's prediction, or just the average reward so far. Then, we fill in the guess everywhere, and correct it at the action that we took:

$$
\rhat{a}(A) = \guess{a} + \frac{\rew{a} - \guess{a}}{p_a} \, \ind{A = a}
$$

This is still right on average, for every action, *no matter how bad the guess is*:

$$
\E_{A \sim p}\bigl[ \rhat{a}(A) \bigr] = \guess{a} + p_a \cdot \frac{\rew{a} - \guess{a}}{p_a} = \rew{a}
$$

The only rule is that we have to make the guess before we see which action we took. A good guess makes the correction small, so dividing it by a small $p_A$ does less damage. The zeros from before are the special case $\guess{a} = 0$.

For example, say that the actions are three buttons, ▲, ■ and ●. Each column below is a vector, with one row for each button. We only see one reward, and we fill in the others with our guesses: zeros, the average reward, or a different guess for each button. <span class="real">Real rewards</span> are red, <span class="guess">guesses</span> are blue, and a guess that we've <span class="filled">corrected</span> is purple, here and in the equations.

<div id="bandit-vectors"><p>If we press ●, we see (?, ?, 9). Zeros give us (0, 0, 45), the average gives us (6.4, 6.4, 19.4), and a guess for each button gives us (6, 7, 13). The real rewards are (5, 7, 9).</p></div>
<script defer src="/blog/js/bandit.js"></script>

So even REINFORCE has an $\class{filled}{\widehat{r}}$. It's just not a very good one.

**The same guess for every action.** Suppose that our guess is a constant, $\guess{a} = \base$. Plug it into the gradient:

$$
\sum_a \rhat{a}(A) \, \grad p_a
= \base \, \underbrace{\sum_a \grad p_a}_{=\,0} + \frac{\rew{A} - \base}{p_A} \, \grad p_A
= (\rew{A} - \base) \, \grad \log p_A
$$

This is REINFORCE with a baseline. The first term vanishes because the probabilities always sum to one, so their gradients sum to zero. In other words, adding a constant to all of the rewards doesn't change the gradient.<footnote>This leads to an easy mistake: fill in the zeros first, and subtract the baseline at the end, $\frac{\rew{a}}{p_a} \, \ind{A = a} - \base$. It looks like a baseline, but it's only a constant shift, so it does nothing. Nothing crashes, and the gradient is still right on average, but it's just as noisy as before. Subtract the baseline *before* dividing by $p_a$.</footnote>

So a baseline is a guess at the rewards that we didn't see.

**A different guess for each action.** Now let the guess depend on the action. This is known as an *action-dependent baseline*. Plug it into the gradient again:

$$
\sum_a \rhat{a}(A) \, \grad p_a
= \underbrace{\sum_a \guess{a} \, \grad p_a}_{\text{not zero!}} + (\rew{A} - \guess{A}) \, \grad \log p_A
$$

The second term looks just like REINFORCE with a baseline, so it's tempting to stop there. But the first term no longer vanishes, and if we leave it out, the gradient is wrong, even on average.

The first term is the gradient that we would get if our guesses were the truth. The second term corrects it, using the one reward that we actually saw.

**Isn't that sum expensive?** It can be, but it only costs computation, not data. We know $p$, and we made up $\class{guess}{c}$, so we can evaluate every term without trying a single action.

If there are too many actions to sum over, we can estimate the first term by sampling. Draw some imaginary actions from $p$, and score them with our guess instead of the real reward:

$$
\sum_a \guess{a} \, \grad p_a \approx \frac{1}{K} \sum_{k=1}^K \guess{A_k} \, \grad \log p_{A_k}, \qquad A_1, \ldots, A_K \simiid p
$$

This adds some noise, but imaginary actions are usually a lot cheaper than real ones, so we can take many of them.

**How much does a good guess help?** Let's go back to our three buttons. Our policy is a softmax, and we want the gradient with respect to its logits. Our guesses have the buttons in the right order, but two of them are off by one:

| Button | ▲ | ■ | ● |
|---|---|---|---|
| Probability, $p_a$ | 0.5 | 0.3 | 0.2 |
| Reward, $\rew{a}$ | <span class="real">5</span> | <span class="real">7</span> | <span class="real">9</span> |
| Guess, $\guess{a}$ | <span class="guess">6</span> | <span class="guess">7</span> | <span class="guess">8</span> |

Everything is small enough to work out exactly:

| How we fill in the blanks | Gradient, on average | Variance | Samples needed |
|---|---|---|---|
| Zeros | $(-0.70, 0.18, 0.52)$ | 31.3 | 167 |
| The average reward, 6.4 | $(-0.70, 0.18, 0.52)$ | 0.99 | 5.3 |
| A guess for each button | $(-0.70, 0.18, 0.52)$ | 0.19 | 1 |
| Same, without the first term | $(-0.35, 0.09, 0.26)$ | 0.19 | never gets there |

The first three are all right on average, but with zeros, we need 167 samples to be as accurate as a single sample with our guesses. The last one is just as quiet, but it's wrong: here, it's only half of the gradient, no matter how many samples we take.

**From bandits to reinforcement learning.** In reinforcement learning, we make a sequence of decisions. At each step, we're in a state $s$, and we pick an action from the policy, $A \sim \pi(\cdot \mid s)$. Each step is a bandit problem of its own: we see how things turned out after the action that we took, and never find out about the others.

So we do the same thing at every step, with $p_a = \pi(a \mid s)$. The reward of an action becomes $\rew{a} = q(s, a)$, the total reward that we expect from there on. We don't see that either, but we do see $\total$, the total reward that we actually got, which is right on average. That's good enough, so we use it in place of the reward:

$$
\rhat{a}(A, \total) = \guess{a} + \frac{\total - \guess{a}}{p_a} \, \ind{A = a}
$$

Our guess, $\guess{a}$, can depend on the state, too. Everything that we said before still holds. The policy gradient just adds up these bandit gradients over the steps.

For more on learning from rewards that we didn't see, see [Counterfactual Reasoning and Learning from Logged Data](/blog/counterfactual-reasoning-and-learning-from-logged-data/).
