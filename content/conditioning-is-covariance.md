title: Conditioning Is Covariance
date: 2026-12-30
comments: true
status: draft
tags: statistics, probability, reinforcement-learning, information-theory

<macros>
\newcommand{\E}{\operatorname{\mathbb{E}}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\Cov}{\operatorname{Cov}}
\newcommand{\KL}{\operatorname{KL}}
\newcommand{\defeq}[0]{\overset{\scriptsize\text{def}}{=}}
</macros>

There are two ways to talk about doing well. You can say that you *succeed* with some probability, or that you earn some *reward* on average. The first way gives you conditional probabilities: what do the successes have in common? The
second gives you variances and covariances: what goes along with a high reward?

They're the same thing. Let $X \sim p$, let $r(X)$ be $1$ if you succeed and $0$ if you don't, let $S$ be the event that you succeed, and let $\mu \defeq \E[r(X)] = \Pr[S]$. Then, for any function $h$,

$$
\E[h(X) \mid S] - \E[h(X)] = \frac{\Cov[h(X), r(X)]}{\mu}
$$

On the left, we look only at the successes, and ask how the average of $h$ changes. On the right, we look at everything, and ask how $h$ goes along with the reward.

The proof is one line. By Bayes' rule, $p(x \mid S) = p(x) \, \frac{r(x)}{\mu}$, so $\E[h(X) \mid S] = \frac{1}{\mu} \E[h(X) \, r(X)]$. Subtract $\E[h(X)]$, and you have the covariance over $\mu$.

**The reward doesn't have to be 0 or 1.** The proof only needs $r(x) \ge 0$ and $\mu > 0$. In that case, *define* $p(x \mid S) \defeq p(x) \, \frac{r(x)}{\mu}$. It's a distribution, and it says to count each $x$ in proportion to its reward.

## Two ways to say everything

Suppose that $X$ is a task, $Y$ is an attempt at it, $r(X, Y)$ is the reward, and $v(x) \defeq \E[r(X, Y) \mid X = x]$ is the pass rate of task $x$. In [How to Think About Bad Luck](/blog/how-to-think-about-bad-luck/), the luck of the draw is how good the
task was, and the luck of the attempt is how you did on it. Each idea comes in two versions:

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

## Imitate your successes

Now, let's learn something. Suppose that $X \sim p_\theta$, and take $h(x) = \nabla \log p_\theta(x)$. Its mean is zero, so

$$
\begin{aligned}
\nabla \log \mu &= \E[\nabla \log p_\theta(X) \mid S] \\
&= \frac{\Cov[\nabla \log p_\theta(X), \; r(X)]}{\mu}
\end{aligned}
$$

The first line says to **imitate your successes**: keep the samples that worked, and raise their probability. That's the idea behind [EM](/blog/the-simple-idea-behind-em/) and STaR. The second line says to **go along with the reward**.
That's the policy gradient, divided by $\mu$. For a small step, they point in the same direction.[ref]EM goes further. It keeps the successes fixed, and fits $\theta$ to them all the way, instead of taking one step.[/ref]

So why bother with both? Because each one shows you something that the other one hides.

**The covariance shows you baselines.** A covariance doesn't change when you add a constant, so you can subtract any $b$ from the reward. That's invisible on the other side, where changing the reward changes what counts as a success. If you add a constant, $b > 0$, to the reward, then
you water down the successes with ordinary samples:

$$
p(x) \, \frac{r(x) + b}{\mu + b} = \frac{\mu}{\mu + b} \, p(x \mid S) + \frac{b}{\mu + b} \, p(x)
$$

The ordinary samples teach you nothing on average, but they add noise. A baseline does the opposite: it takes the ordinary samples back out.

**The conditional shows you how to sample.** If you can draw from $p(x \mid S)$ directly, or get close, then every sample counts. That's hard to see from the covariance.

## A little bit of conditioning

Conditioning is all or nothing. But you can also turn it up slowly, with

$$
p_\beta(x) \propto p(x) \, e^{\beta \, r(x)}
$$

At $\beta = 0$, that's $p$. As $\beta \to \infty$, it keeps only the best. In between, every little bit of conditioning is a covariance:

$$
\frac{d}{d\beta} \E_{X \sim p_\beta}[h(X)] = \Cov_{X \sim p_\beta}[h(X), r(X)]
$$

This works for any bounded reward, even a negative one. In statistical physics, it's known as a fluctuation-response relation: how much a system moves when you push it depends on how much it was already wiggling.

## You've seen this before

**The friendship paradox.** On average, your friends have more friends than you do. Pick a random person, and let $r$ be how many friends they have. Pick a random friendship instead, and you get people in proportion to how many friends they have, which is
$p(x \mid S)$. Take $h = r$:

$$
\E[r(X) \mid S] = \mu + \frac{\Var[r(X)]}{\mu}
$$

It's never less than $\mu$, because a variance is never negative ([Feld, 1991](https://doi.org/10.1086/229693)).

**Evolution.** Let $r$ be how many children an animal has, and let $h$ be any trait that it passes on, like how tall it is. Then the average of the next generation changes by $\frac{\Cov[h(X), r(X)]}{\mu}$. That's the main term of the Price equation, from a paper
with the right title: "Selection and Covariance" ([Price, 1970](https://doi.org/10.1038/227520a0)).
