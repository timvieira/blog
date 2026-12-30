title: Imitate Your Successes or Maximize Your Reward?
date: 2026-12-30
comments: true
status: draft
ai: true
tags: machine-learning, reinforcement-learning, statistics

<macros>
\newcommand{\E}{\operatorname{\mathbb{E}}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\Cov}{\operatorname{Cov}}
\newcommand{\KL}{\operatorname{KL}}
\newcommand{\defeq}[0]{\overset{\scriptsize\text{def}}{=}}
</macros>

Suppose that you have a language model, and a way to check its answers. How do you make it better? There are two popular recipes:

- **Imitate your successes.** Let the model try, keep the attempts that worked, and train on them as if they were data. This goes by many names, such as STaR ([Zelikman et al., 2022](https://arxiv.org/abs/2203.14465)), rejection sampling fine-tuning, and filtered behavior cloning.
- **Maximize your reward.** Give each attempt a reward, and follow the policy gradient.

One looks like supervised learning, and the other looks like reinforcement learning. But they start out in exactly the same direction. This post is about why, and about the three choices that pull them apart: *which tasks count*, *how far you go*, and *what you do with your failures*.

## They start out the same

Let $X$ be a task, let $Y \sim p_\theta(\cdot \mid X)$ be the model's attempt at it, and let the reward, $r(X, Y)$, be $1$ if the attempt succeeds and $0$ if it doesn't. Let $S$ be the event that it succeeds. The pass rate on a task is $v_\theta(x) \defeq \E[r(X, Y) \mid X = x] = \Pr[S \mid X = x]$, and overall, it's
$\mu_\theta \defeq \E[v_\theta(X)] = \Pr[S]$.

To imitate our successes, we follow the average gradient of $\log p_\theta$ over the successes. To maximize our reward, we follow $\nabla \mu_\theta$. They're the same, up to a scale:

$$
\E[\nabla \log p_\theta(Y \mid X) \mid S] = \nabla \log \mu_\theta = \frac{\nabla \mu_\theta}{\mu_\theta}
$$

This is a special case of a handy fact: **conditioning is covariance.** For any function $h$,

$$
\begin{aligned}
&\E[h(X, Y) \mid S] - \E[h(X, Y)] \\
&\quad = \frac{\Cov[h(X, Y), \, r(X, Y)]}{\mu_\theta}
\end{aligned}
$$

On the left, we look only at the successes, and ask how the average of $h$ changes. On the right, we look at everything, and ask how $h$ goes along with the reward.[ref]It's also how evolution works. Let $r$ be how many children an animal has, and
let $h$ be a trait that it passes on. Then this is how the average of $h$ changes in one generation. It's the main term of the Price equation, from a paper called "Selection and Covariance" ([Price, 1970](https://doi.org/10.1038/227520a0)).[/ref]

<details class="derivation" markdown="1">
<summary>Derivation</summary>

By Bayes' rule, the successes are distributed as $p(x, y \mid S) = p(x, y) \, \frac{r(x, y)}{\mu_\theta}$. So $\E[h(X, Y) \mid S] = \frac{1}{\mu_\theta} \E[h(X, Y) \, r(X, Y)]$. Subtract $\E[h(X, Y)]$, and we have the covariance over $\mu_\theta$.

Now, take $h = \nabla \log p_\theta$. Its mean is zero, so what's left is $\frac{1}{\mu_\theta} \E[r(X, Y) \, \nabla \log p_\theta(Y \mid X)]$. That's the policy gradient, divided by $\mu_\theta$.

This works for any reward, as long as it's never negative. In that case, "success" means to count each attempt in proportion to its reward.

</details>

So if you make one attempt at each task, train on the successes, and take one small step, then you're doing reinforcement learning. The differences are in everything after "if".

## Which tasks count?

Suppose that you make $M$ attempts at each task. If you pool all of the successes and train on them, nothing changes. But the easy tasks have most of the successes, so it's tempting to even things out, and average over the successes of each task first. That seems harmless. But now, a task that you passed once counts as much as a task that you passed every time, so you're no longer maximizing the average reward.

In fact, we can say what you're maximizing. Every method in this family follows $\E[w(v_\theta(X)) \, \nabla v_\theta(X)]$, for some weight, $w$. Here's what they do for a task that you pass 90%, 50%, or 5% of the time:

<div style="overflow-x:auto" markdown="1">

| | Weight, $w(v)$ | 90% | 50% | 5% |
|---|---|---:|---:|---:|
| Expected reward | $1$ | 1 | 1 | 1 |
| Average the successes, $M = 4$ | $\frac{1 - (1 - v)^M}{v}$ | 1.1 | 1.9 | 3.7 |
| Average the successes, $M \to \infty$ | $\frac{1}{v}$ | 1.1 | 2 | 20 |
| GRPO | $\frac{1}{\sqrt{v (1 - v)}}$ | 3.3 | 2 | 4.6 |

</div>

The weight $\frac{1}{v}$ belongs to the objective $\E[\log v_\theta(X)]$. So **with one attempt per task, imitation maximizes your average pass rate, and with many attempts, averaged by task, it maximizes your average *log* pass rate.** In between, more attempts take you from one to the other.
This is worked out by [Tajwar et al. (2026)](https://arxiv.org/abs/2602.02710), who call it maximum likelihood reinforcement learning. The weights in the table are theirs. (GRPO's comes from dividing by the standard deviation of the rewards.)

<details class="derivation" markdown="1">
<summary>Derivation</summary>

Fix a task, $x$. Given at least one success, each success is a sample from $p_\theta(y \mid x, S)$, and the average of $\nabla \log p_\theta(y \mid x)$ under that distribution is $\nabla \log v_\theta(x) = \frac{\nabla v_\theta(x)}{v_\theta(x)}$. The chance of at least one success in $M$ attempts is $1 - (1 - v_\theta(x))^M$. Multiply them.

</details>

Neither one is right or wrong. If you care about how many tasks you pass, maximize the reward. If you'd trade a few points on the easy tasks for a foothold on the hard ones, use the log. But it should be a choice, and not an accident of how you filtered your data.

## How far do you go?

The policy gradient takes a small step, and then collects new attempts. Imitation often keeps going, until the model fits the successes. What if it fit them perfectly? Then the new model would be the old one, conditioned on success.

To say how good that is, let's allow the outcome to be partly luck. Let $q(x, y)$ be the chance that attempt $y$ succeeds at task $x$, so the old pass rate is $v_\theta(x) = \E[q(x, Y) \mid X = x]$. The new pass rate is

$$
v_\theta(x) + \frac{\Var[q(x, Y) \mid X = x]}{v_\theta(x)}
$$

That's the handy fact again, with $h = q$. A variance is never negative, so in this ideal case, **imitating your successes never hurts, and it helps the most when some of your attempts are much better than others.**[ref]You may know this one as the friendship paradox: on average, your friends have more friends than you do
([Feld, 1991](https://doi.org/10.1086/229693)). If $q$ is how many friends someone has, then picking a random friendship is picking a person in proportion to $q$.[/ref]

- **If there's no luck,** as with a perfect checker, then $q$ is always 0 or 1, and the new pass rate comes out to exactly 1. One round of imitation would solve every task that the model has any chance of solving. Of course, it doesn't work that way. You only have a few successes for each task, and the model has to generalize from them.
- **If it's mostly luck,** then you hardly move. [Russo (2026)](https://arxiv.org/abs/2601.18175) has a nice example with two actions, which succeed 49.5% and 50.5% of the time. The worse one has almost as many successes as the better one, so imitation barely tells them apart, and it takes you from 50% to 50.005%.

Russo also shows that imitation solves a trust-region problem: it makes the biggest improvement that it can without straying too far from the old model, and the data decides how far is too far.

## What do you do with your failures?

Imitation throws the failures away. The policy gradient can use them, by subtracting a baseline, $b$:

$$
\bigl( r(X, Y) - b(X) \bigr) \, \nabla \log p_\theta(Y \mid X)
$$

In a covariance, a constant doesn't matter, so any baseline gives the same gradient on average. **Imitation is the policy gradient with a baseline of zero.** That's unbiased, but it's noisy. A good baseline is close to the pass rate, $v_\theta(x)$, so a baseline of zero is off by about $v_\theta(x)$, and
[the cost of the wrong baseline](/blog/how-to-think-about-bad-luck/#which-luck-is-noise) goes up with its square.

Here's what that means for one task with 16 possible answers, 4 of them right. This is the noise in the gradient from one attempt (the exact variance, summed over the coordinates):

| Pass rate | Imitate, $b = 0$ | Baseline, $b = v_\theta(x)$ |
|---:|---:|---:|
| 4% | 0.045 | 0.043 |
| 25% | 0.22 | 0.16 |
| 48% | 0.38 | 0.21 |
| 71% | 0.54 | 0.19 |
| 95% | 0.71 | 0.06 |

**When you're bad, your failures barely matter. When you're good, they matter a lot.** If you almost always fail, then a failure is no surprise, and there's nothing to learn from it. If you almost always succeed, then a *success* is no surprise. But imitation doesn't know that. It keeps pushing
the model toward whatever it just did, and most of that is noise.

This is a toy, so don't read too much into it. But it fits with something that [Xiong et al. (2025)](https://arxiv.org/abs/2504.11343) saw when they trained language models on math problems: a method that only uses successes learned faster at first, and GRPO passed it later on. They
have a different explanation, which is that it stops exploring too early. Both could be true.

## So, which one?

It's the wrong question. There are three questions, and you can answer them one at a time:

| | Imitate | Maximize |
|---|---|---|
| Which tasks count? | the hard ones more, if you make many attempts | all the same |
| How far do you go? | often all the way | one small step |
| What about failures? | ignore them | use a baseline |

You can mix them. You could weight the hard tasks more, *and* use a baseline, *and* take small steps. So when somebody says that one recipe beats the other, ask which of the three made the difference.

## Appendix: luck, both ways

[How to Think About Bad Luck](/blog/how-to-think-about-bad-luck/) splits the reward into the luck of the draw (was it an easy task?) and the luck of the attempt. Since conditioning is covariance, there are two ways to do that. From here on, I'll drop the $\theta$.

<div style="overflow-x:auto" markdown="1">

| | Expected reward | Probability of success |
|---|---|---|
| Luck of the draw | $v(x) - \mu$ | $\frac{v(x)}{\mu} = \frac{p(x \mid S)}{p(x)}$ |
| Luck of the attempt | $r(x, y) - v(x)$ | $\frac{r(x, y)}{v(x)} = \frac{p(y \mid x, S)}{p(y \mid x)}$ |
| Together | add them | multiply them |
| Normal luck | $0$ | $1$ |
| Total luck | $\Var[r(X, Y)]$ | $-\log \mu$ |

</div>

The last row needs some explaining. The variance of the reward splits into two parts, one for each kind of luck:

$$
\begin{aligned}
\Var[r(X, Y)] &= \underbrace{\Var[v(X)]}_{\text{draw}} \\
&+ \underbrace{\E\bigl[ \Var[r(X, Y) \mid X] \bigr]}_{\text{attempt}}
\end{aligned}
$$

On the other side, if the reward is 0 or 1, then finding out that you succeeded is worth $-\log \mu$ nats of information. The chain rule splits it in the same way:

$$
\begin{aligned}
-\log \mu &= \underbrace{\KL\bigl( p(x \mid S) \,\|\, p(x) \bigr)}_{\text{draw}} \\
&+ \underbrace{\E\bigl[ \KL\bigl( p(y \mid X, S) \,\|\, p(y \mid X) \bigr) \mid S \bigr]}_{\text{attempt}}
\end{aligned}
$$

<details class="derivation" markdown="1">
<summary>Derivation</summary>

Together, the two terms are $\KL\bigl( p(x, y \mid S) \,\|\, p(x, y) \bigr)$, by the chain rule for KL divergence. Since $\frac{p(x, y \mid S)}{p(x, y)} = \frac{r(x, y)}{\mu}$, that's

$$
\E\!\left[ \log \frac{r(X, Y)}{\mu} \,\middle|\, S \right] = -\log \mu
$$

because the reward of a success is $1$. In general, there's an extra term, $\E[\log r(X, Y) \mid S]$.

</details>

**Example.** Half of the tasks are easy, and you pass 90% of them. The other half are hard, and you pass 30%. So $\mu = 0.6$. The variance is $0.24 = 0.09 + 0.15$, so the draw is 38% of the luck. The information is
$0.51 = 0.13 + 0.38$ nats, so the draw is 26% of the luck. They agree on what the parts are, but not on how big they are. The bridge between them is the $\chi^2$ divergence, which is a variance *and* a divergence:

$$
\begin{aligned}
\chi^2\bigl( p(x \mid S) \,\|\, p(x) \bigr) &= \Var\!\left[ \frac{p(X \mid S)}{p(X)} \right] \\
&= \frac{\Var[v(X)]}{\mu^2}
\end{aligned}
$$
