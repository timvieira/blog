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
\newcommand{\noisy}{\class{real}{R}}
\newcommand{\ind}[1]{\boldsymbol{1}[#1]}
</macros>

<style>.real{color:#c81f16}.guess{color:#0d4f9e}.filled{color:#7a1fa2}</style>

You take an action, and you see its reward. You never find out what the other actions would have paid. This is called *bandit feedback*.

<div id="bandit-doors">A critter opens one of three doors, and is happy with the reward behind it. Then it wonders what was behind the other two. Whenever it looks away from one of them, somebody peeks out.</div>
<script defer src="/blog/js/bandit-doors.js"></script>

It would be a lot easier to learn if we could see the reward of every action. So let's fill in the blanks: make up a reward for each action, in a way that's right on average, and then pretend that we saw them all.

Say that each action $a$ has a reward, $\rew{a}$, and that we take it with probability $\pi_a$. We draw one action, $A \sim \pi$, and see its reward, $\rew{A}$.

Here's the recipe: guess the reward of every action, and then correct the guess for the one that we took. If our guesses are $\guess{a}$, then we fill in

$$
\rhat{a}(A) = \underbrace{\guess{a} \vphantom{\frac{\rew{a}}{\pi_a}}}_{\class{guess}{\text{guess}}} + \underbrace{\frac{\rew{a} - \guess{a}}{\pi_a} \, \ind{A = a}}_{\text{probabilistic correction}}
$$

The guesses can be anything, as long as we make them before we see which action we took.<footnote>Formally, the guesses have to be [*predictable*](https://en.wikipedia.org/wiki/Predictable_process): they can depend on anything that happened before we drew the action, such as earlier actions and their rewards, but not on the action itself or its reward.</footnote> They could be a model's predictions, the average reward so far, or just zeros. Why divide by $\pi_a$? We only see this reward a $\pi_a$ fraction of the time, so when we do, the correction has to count $1/\pi_a$ times.

For example, say that the actions are three buttons, ▲, ■ and ●. Each column below is a vector, with one row for each button. We only see one reward, and we fill in the others with our guesses: zeros, the average reward, or a different guess for each button. <span class="real">Real rewards</span> are red, <span class="guess">guesses</span> are blue, and a guess that we've <span class="filled">corrected</span> is purple, here and in the equations.

<div id="bandit-vectors"><p>If we press ●, we see (?, ?, 9). Zeros give us (0, 0, 45), the average gives us (6.4, 6.4, 19.4), and a guess for each button gives us (6, 7, 13). The real rewards are (5, 7, 9).</p></div>
<script defer src="/blog/js/bandit.js"></script>

**Does it work?** It's right on average, for every action $a$ that we might have taken ($\pi_a > 0$), *no matter how bad the guesses are*:<footnote>When the guesses are zeros, this is the Horvitz–Thompson estimator, for a sample of just one action. For more on it, see [Estimating Means in a Finite Universe](/blog/estimating-means-in-a-finite-universe/) and [Better Sampling with Replacement](/blog/better-sampling-with-replacement/).</footnote>

$$
\E_{A \sim \pi}\bigl[ \rhat{a}(A) \bigr] = \guess{a} + \pi_a \cdot \frac{\rew{a} - \guess{a}}{\pi_a} = \rew{a}
$$

But good guesses are still better than bad ones. A good guess makes the correction small, so dividing it by a small $\pi_A$ does less damage.

**What is it good for?** Now we can pretend that we saw every reward. For example, say that the policy $\pi$ has parameters $\theta$, and we want to improve its expected reward. If we knew all of the rewards, the gradient would be a sum over actions:

$$
\grad \, \E_{A \sim \pi}[\rew{A}] = \sum_a \rew{a} \, \grad \pi_a
$$

We don't, so we use $\rhat{a}(A)$ in place of $\rew{a}$. The sum is linear in the rewards, so the result is still right on average. Since $\grad \pi_A / \pi_A = \grad \log \pi_A$, it simplifies to

$$
\sum_a \rhat{a}(A) \, \grad \pi_a
= \sum_a \guess{a} \, \grad \pi_a + (\rew{A} - \guess{A}) \, \grad \log \pi_A
$$

The first term is the gradient that we would get if our guesses were the truth. The second term corrects it, using the one reward that we actually saw.

Any guesses will do, but a few choices have names.

**Zeros.** If $\guess{a} = 0$, then the first term is zero, and we're left with $\rew{A} \, \grad \log \pi_A$. This is REINFORCE ([Williams, 1992](https://doi.org/10.1007/BF00992696)). So even REINFORCE has an $\class{filled}{\widehat{r}}$. It's just not a very good one.

**The same guess for every action.** If $\guess{a} = \base$, then the first term is still zero:

$$
\sum_a \base \, \grad \pi_a = \base \, \grad \sum_a \pi_a = \base \, \grad 1 = 0
$$

The probabilities always sum to one, so adding a constant to all of the rewards doesn't change the gradient.<footnote>This leads to an easy mistake: fill in the zeros first, and subtract the baseline at the end, $\frac{\rew{a}}{\pi_a} \, \ind{A = a} - \base$. It looks like a baseline, but it's only a constant shift, so it does nothing. Nothing crashes, and the gradient is still right on average, but it's just as noisy as before. Subtract the baseline *before* dividing by $\pi_a$.</footnote> We're left with $(\rew{A} - \base) \, \grad \log \pi_A$, which is REINFORCE with a baseline. So a baseline is a guess at the rewards that we didn't see.

**A different guess for each action.** This is known as an *action-dependent baseline*, and now the first term is *not* zero. It's tempting to leave it out, since we didn't need it in the other two cases, and the second term looks just like REINFORCE with a baseline. But then the gradient is wrong, even on average.

**Computing the first term.** The first term doesn't need any more data: we know $\pi$, and we made up $\class{guess}{c}$. If there are too many actions to sum over, we can estimate it by sampling. Draw some imaginary actions from $\pi$, and score them with our guess instead of the real reward:

$$
\sum_a \guess{a} \, \grad \pi_a \approx \frac{1}{K} \sum_{k=1}^K \guess{A_k} \, \grad \log \pi_{A_k}, \qquad A_1, \ldots, A_K \simiid \pi
$$

This adds some noise, but imaginary actions are usually a lot cheaper than real ones, so we can take many of them.

**How much does a good guess help?** Let's go back to our three buttons. Our policy is a softmax, and we want the gradient with respect to its logits. Our guesses have the buttons in the right order, but two of them are off by one:

| Button | ▲ | ■ | ● |
|---|---|---|---|
| Probability, $\pi_a$ | 0.5 | 0.3 | 0.2 |
| Reward, $\rew{a}$ | <span class="real">5</span> | <span class="real">7</span> | <span class="real">9</span> |
| Guess, $\guess{a}$ | <span class="guess">6</span> | <span class="guess">7</span> | <span class="guess">8</span> |

Everything is small enough to work out exactly (the variance is the total over the three logits):

| How we fill in the blanks | Gradient, on average | Variance | Samples needed |
|---|---|---|---|
| Zeros | $(-0.70, 0.18, 0.52)$ | 31.3 | 167 |
| The average reward, 6.4 | $(-0.70, 0.18, 0.52)$ | 0.99 | 5.3 |
| A guess for each button | $(-0.70, 0.18, 0.52)$ | 0.19 | 1 |
| Same, without the first term | $(-0.35, 0.09, 0.26)$ | 0.19 | never gets there |

The first three are all right on average, but with zeros, we need 167 samples to be as accurate as a single sample with our guesses. The last one is just as quiet, but it's wrong: here, it's only half of the gradient, no matter how many samples we take.

**What if the rewards are noisy?** Let $\rew{a}$ be the average reward of action $a$, and suppose that we see a noisy reward, $\noisy$, that's right on average. Then, we use $\noisy$ in place of $\rew{a}$:

$$
\rhat{a}(A, \noisy) = \guess{a} + \frac{\noisy - \guess{a}}{\pi_a} \, \ind{A = a}
$$

Everything that we said before still holds. But even a perfect guess, $\guess{a} = \rew{a}$, can't get rid of the noise in $\noisy$.<footnote>If the reward of action $a$ has variance $\sigma_a^2$, then the variance of what we fill in is $\bigl( \frac{1}{\pi_a} - 1 \bigr) (\rew{a} - \guess{a})^2 + \frac{\sigma_a^2}{\pi_a}$. A better guess only helps with the first part.</footnote>

**From bandits to reinforcement learning.** In reinforcement learning, we make a sequence of decisions. At each step, we're in a state $s$, and we pick an action from the policy, $A \sim \pi(\cdot \mid s)$. Each step is a bandit problem of its own: we see how things turned out after the action that we took, and never find out about the others.

So we do the same thing at every step, with $\pi_a = \pi(a \mid s)$. The reward of an action becomes $\rew{a} = q(s, a)$, the total reward that we expect from there on. We don't see that, but we do see the return, $\noisy$, which is a noisy reward that's right on average, so we already know what to do with it.

Our guess, $\guess{a}$, can depend on the state, too. The policy gradient just adds up these bandit gradients over the steps.

For more on learning from rewards that we didn't see, see [Counterfactual Reasoning and Learning from Logged Data](/blog/counterfactual-reasoning-and-learning-from-logged-data/).
