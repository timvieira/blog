title: Control Variates Are Just Linear Regression
date: 2026-12-29
comments: true
status: draft
ai: true
tags: statistics, sampling, Monte-Carlo, variance-reduction, interactive

<macros>
\newcommand{\E}{\operatorname{\mathbb{E}}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\Cov}{\operatorname{Cov}}
\newcommand{\KL}{\operatorname{KL}}
\newcommand{\defeq}[0]{\overset{\scriptsize\text{def}}{=}}
\newcommand{\simiid}[0]{\overset{\tiny\text{i.i.d.}}{\sim}}
\newcommand{\muhat}[1]{\widehat{\mu}_{\text{#1}}}
</macros>

Let $X \sim p$. We want to estimate $\mu \defeq \E[f(X)]$ by sampling, and there is some
other function $g$ for which we already know $\E[g(X)]$. Say it's zero.[ref]If it's known but isn't zero, use
$g(X) - \E[g(X)]$ instead.[/ref] Throughout, capital letters are random, and $f$ and $g$ are ordinary
functions, so $f(X)$ and $g(X)$ are random variables.

Draw some samples of $X$. The average of $g$ on them won't be exactly zero. *That's error
you can see*: you know what the answer should have been, so you know how unlucky your
sample was about $g$. If $f(X)$ tends to be high when $g(X)$ is high, then the same bad
luck probably pushed your estimate of $\mu$ too high, too. So push it back down. If $f(X)$ tends to be *low* when $g(X)$ is high,
push it up instead. That works just as well.

That's a **control variate**. The only question is how far to push, and the answer
is linear regression.

**The short version:**

- A control variate is error you can see. Use it to correct for error you can't.
- To use one, [run a regression and report the intercept](#control-variates-are-regression). To understand one, [draw a right triangle](#the-geometry).
- If you have [more than one](#more-than-one-control-variate), it's multiple regression, and $1 - R^2$ is what's left.
- You can be [wrong about the slope](#dont-interpret-the-slope), but not about the mean of $g$.
- A good $g$ [predicts $f$](#where-do-control-variates-come-from), and it matters as much as the slope.

Then we'll put it to work on [estimating the KL divergence](#example-estimating-kl-divergence) between two language models. The boxes that fold open
have derivations and detours, and you can skip them all.

This is a companion to [How to Think About Bad Luck](/blog/how-to-think-about-bad-luck/), which is about when to use a control variate, and what else you could do.

## Control variates are regression

Let $X^{(1)}, \ldots, X^{(M)} \simiid p$. The Monte Carlo estimator of $\mu$ is the sample average of $f$, and we can
compute the sample average of $g$, too:

$$
\begin{aligned}
\muhat{MC} \defeq \bar{f} &\defeq \frac{1}{M} \sum_{m=1}^M f(X^{(m)}) \\
\bar{g} &\defeq \frac{1}{M} \sum_{m=1}^M g(X^{(m)})
\end{aligned}
$$

Plot the points $(g(X^{(m)}), f(X^{(m)}))$, and fit a line by least squares:

$$
\begin{aligned}
&(\widehat{\alpha}, \widehat{\lambda}) \defeq \\
&\quad \underset{\alpha, \lambda}{\operatorname{argmin}} \sum_{m=1}^M \Bigl( f(X^{(m)}) - \alpha - \lambda \, g(X^{(m)}) \Bigr)^2
\end{aligned}
$$

<details class="derivation" markdown="1">
<summary>The solution</summary>

$$
\begin{aligned}
\widehat{\lambda} &= \frac{\sum_{m=1}^M \bigl(f(X^{(m)}) - \bar{f}\bigr) \bigl(g(X^{(m)}) - \bar{g}\bigr)}{\sum_{m=1}^M \bigl(g(X^{(m)}) - \bar{g}\bigr)^2} \\[4pt]
\widehat{\alpha} &= \bar{f} - \widehat{\lambda} \, \bar{g}
\end{aligned}
$$

</details>

**The intercept is your estimate of $\mu$**: $\muhat{CV} \defeq \widehat{\alpha}$. The line passes through
$(\bar{g}, \bar{f})$, where your sample landed. We follow it back to zero on the horizontal axis, because $\E[\bar{g}] = 0$.
The slope says how much bad luck in $f$ comes with each unit of bad luck in $g$.

**Example.** Let $U$ be uniform on $[0,1]$. Let's estimate $\E[e^U] = e - 1 \approx 1.718$, so $f(u) = e^u$, using
$g(u) = u - \tfrac{1}{2}$. The exponential is close to a straight line
on this interval, so $g(U)$ predicts $f(U)$ well.

```python
import numpy as np
u = np.random.default_rng(0).random(100)
f, g = np.exp(u), u - 0.5

f.mean()                                 # plain Monte Carlo
slope, intercept = np.polyfit(g, f, 1)   # the intercept is the better estimate
```

With $M=100$, the intercept's variance is about 60 times smaller than plain Monte
Carlo's. We'd need about 6,000 samples to do as well without $g$.

### The geometry

Why is regression the right thing to do? For any fixed $\lambda \in \mathbb{R}$, consider the estimator

$$
\begin{aligned}
\widehat{\mu}_\lambda &\defeq \bar{f} - \lambda \, \bar{g} \\
&= \frac{1}{M} \sum_{m=1}^M \bigl( f(X^{(m)}) - \lambda \, g(X^{(m)}) \bigr)
\end{aligned}
$$

It's unbiased, because $\E[\widehat{\mu}_\lambda] = \mu - \lambda \, \E[g(X)] = \mu$. So
there's a whole line of unbiased estimators, and $\lambda = 0$ is plain Monte Carlo. We want the one with the least variance:

$$
\Var[\widehat{\mu}_\lambda] = \tfrac{1}{M} \, \Var[f(X) - \lambda \, g(X)]
$$

Now, picture the random variables $f(X) - \mu$ and $g(X)$ as arrows, with covariance as the inner product. Then,

- the length of an arrow is its standard deviation, $\sigma_f \defeq \sqrt{\Var[f(X)]}$ or $\sigma_g \defeq \sqrt{\Var[g(X)]}$;
- the cosine of the angle $\theta$ between them is the correlation, $\rho$, of $f(X)$ and $g(X)$;
- uncorrelated means perpendicular.

Changing $\lambda$ slides $f(X) - \mu - \lambda \, g(X)$ along a line parallel to $g(X)$.
Its distance to the origin is its standard deviation. So, **the best estimator is
the point on the line that's closest to the origin**, and we find it by dropping a
perpendicular.

We can see the same thing in the samples. Fit a line to the points $(g(X^{(m)}), f(X^{(m)}))$, then
slide each point along the slope until it reaches the vertical axis. It lands at
$f(X^{(m)}) - \widehat{\lambda} \, g(X^{(m)})$. Least squares picks the slope that makes the landing
spots as tightly packed as possible.[ref]The variance of the landing spots is the mean
squared residual, which is what least squares minimizes.[/ref] That's the shortest
distance to the origin, *as measured by the sample*. With more samples, the
measurements get better, and **the fitted slope tends to the foot of the
perpendicular**.

<div id="cv-figure"></div>
<script defer src="/blog/js/play-bar.js"></script>
<script defer src="/blog/js/control-variates.js"></script>

The yellow dot is the intercept, our estimate of $\mu$, which is the dashed line. The
critter stands at the fitted slope. Press play to add samples, and it settles at $\lambda^*$. You can
also drag it to try a slope of your own.

Everything you'd want to know is in this picture.

**The best slope.** At the foot of the perpendicular, what's left of $f(X)$ is
uncorrelated with $g(X)$: $\Cov[f(X) - \lambda^* g(X), \; g(X)] = 0$. Solving for the slope,

$$
\lambda^* = \frac{\Cov[f(X), g(X)]}{\Var[g(X)]}
$$

which is what the slope of the regression line, $\widehat{\lambda}$, tends to.

**How much it helps.** The leftover side of the right triangle has length
$\sigma_f \, |\sin\theta|$, so

$$
\Var[f(X) - \lambda^* g(X)] = (1 - \rho^2) \, \Var[f(X)]
$$

A correlation of $0.9$ is worth about $5\times$ as many samples; $0.99$ is worth
about $50\times$. The sign of $\rho$ doesn't matter: if the correlation
is negative, so is the best slope, and the picture is a mirror image. (Try it in the figure.) All that matters is that $g(X)$ tells you
*something* about $f(X)$. The only useless control variate is an uncorrelated one.

**The cost of the wrong slope.** If we use $\lambda$ instead of $\lambda^*$, we're
off to the side of the foot by $|\lambda - \lambda^*| \, \sigma_g$. By the
Pythagorean theorem,

$$
\begin{aligned}
\Var[f(X) - \lambda \, g(X)]
&= \underbrace{(1 - \rho^2)\,\Var[f(X)]}_{\text{the best we can do}} \\
&+ \underbrace{(\lambda - \lambda^*)^2 \, \Var[g(X)]}_{\text{the wrong slope}}
\end{aligned}
$$

<details class="derivation" markdown="1">
<summary>Derivation without the picture</summary>

Expand the variance, and complete the square in $\lambda$:

$$
\begin{aligned}
&\Var[f(X) - \lambda \, g(X)] \\
&= \Var[f(X)] - 2 \lambda \Cov[f(X), g(X)] \\
&\quad + \lambda^2 \Var[g(X)] \\
&= \Var[f(X)] - \frac{\Cov[f(X), g(X)]^2}{\Var[g(X)]} \\
&\quad + \Var[g(X)] \left( \lambda - \frac{\Cov[f(X), g(X)]}{\Var[g(X)]} \right)^2
\end{aligned}
$$

The last term is zero at $\lambda = \lambda^*$. The first two terms are $(1 - \rho^2) \, \Var[f(X)]$, because $\rho^2 = \frac{\Cov[f(X), g(X)]^2}{\Var[f(X)] \, \Var[g(X)]}$.

</details>

**How wrong the slope can be.** The picture is symmetric about the foot. Plain Monte
Carlo sits at $\lambda = 0$, so we match it again at $2\lambda^*$. When $\lambda^* \neq 0$,

$$
\Var[\widehat{\mu}_\lambda] < \Var[\muhat{MC}]
\iff
|\lambda - \lambda^*| < |\lambda^*|
$$

So anything strictly between $0$ and $2\lambda^*$ is an improvement, and anything outside is *worse than doing nothing*.

### Estimating the slope

We rarely know $\lambda^*$, so we estimate it. If we use the same samples, that's the regression, $\muhat{CV}$. It's slightly biased, because
$\widehat{\lambda}$ and $\bar{g}$ come from the same samples. The bias is usually $\mathcal{O}(1/M)$, which is small next to the standard error, $\mathcal{O}(1/\sqrt{M})$.

If you need it to be exactly unbiased, fit the slope on *other* samples. Since $\widehat{\lambda}_{\text{pilot}}$ is then independent of $\bar{g}$,

$$
\E[\widehat{\lambda}_{\text{pilot}} \, \bar{g}] = \E[\widehat{\lambda}_{\text{pilot}}] \, \E[\bar{g}] = 0
$$

So **a bad slope costs variance, never bias.** This matters most when many small-sample estimates get averaged together, as
in stochastic gradient descent, because averaging removes variance but not bias.

<details class="derivation" markdown="1">
<summary>Pilots and splits, in detail</summary>

**How big is the bias?** With the same samples,

$$
\E[\muhat{CV}] - \mu = -\E[\widehat{\lambda} \, \bar{g}] = -\Cov[\widehat{\lambda}, \bar{g}]
$$

**What does a bad pilot cost?** The estimator is $\muhat{pilot} \defeq \bar{f} - \widehat{\lambda}_{\text{pilot}} \, \bar{g}$, and its variance is

$$
\begin{aligned}
\Var[\muhat{pilot}]
= &\tfrac{1}{M} (1 - \rho^2) \, \Var[f(X)] \\
{}+{} &\tfrac{1}{M} \, \E\bigl[(\widehat{\lambda}_{\text{pilot}} - \lambda^*)^2\bigr] \, \Var[g(X)]
\end{aligned}
$$

To see why, use the law of total variance, conditioning on the pilot's slope:

$$
\begin{aligned}
\Var[\muhat{pilot}]
&= \E\Bigl[ \Var\bigl[\muhat{pilot} \mid \widehat{\lambda}_{\text{pilot}}\bigr] \Bigr] \\
&+ \Var\Bigl[ \E\bigl[\muhat{pilot} \mid \widehat{\lambda}_{\text{pilot}}\bigr] \Bigr]
\end{aligned}
$$

The second term is zero, because $\E[\muhat{pilot} \mid \widehat{\lambda}_{\text{pilot}}] = \mu$ for every slope. In the first,
$\widehat{\lambda}_{\text{pilot}}$ is fixed, so the variance is the one we already worked out, with $\lambda = \widehat{\lambda}_{\text{pilot}}$.

**Don't waste the pilot.** Cut the samples into two halves, $A$ and $B$, and fit a slope on each half. Use each slope on the *other* half, and average:

$$
\begin{aligned}
\muhat{split} \defeq \tfrac{1}{2} \Bigl( &\bar{f}_A - \widehat{\lambda}_B \, \bar{g}_A \\
{}+{} &\bar{f}_B - \widehat{\lambda}_A \, \bar{g}_B \Bigr)
\end{aligned}
$$

Each half is unbiased, for the same reason as the pilot, and no samples are wasted.

</details>

## More than one control variate

If one is good, are more better? Suppose we have $K$ functions, and stack them into a vector,
$\boldsymbol{g}(X) \defeq (g_1(X), \ldots, g_K(X))$, with $\E[\boldsymbol{g}(X)] = \boldsymbol{0}$. This is multiple regression: put $g_k(X^{(m)})$ in row $m$ and column $k$ of a matrix, add a column of ones, and
report the intercept.

```python
def control_variates(f, G):
    # f[m] = f(X^(m)) and G[m,k] = g_k(X^(m)), where E[g_k(X)] = 0
    A = np.column_stack([np.ones(len(f)), G])
    return np.linalg.lstsq(A, f, rcond=None)[0][0]
```

Everything carries over. Write $\boldsymbol{\Sigma} \defeq \Var[\boldsymbol{g}(X)]$ for the $K \times K$ covariance matrix of the controls, and $\boldsymbol{c} \defeq \Cov[\boldsymbol{g}(X), f(X)]$ for the vector of their covariances with $f(X)$:

<div style="overflow-x:auto" markdown="1">

| | One | Many |
|---|---|---|
| Unbiased estimators | a line | a plane (or bigger) |
| Best slope | $\frac{\Cov[f(X), \, g(X)]}{\Var[g(X)]}$ | $\boldsymbol{\Sigma}^{-1} \boldsymbol{c}$ |
| Variance left over | $1 - \rho^2$ | $1 - R^2$ |

</div>

$R^2$ is the usual one from regression: the fraction of $\Var[f(X)]$ that's explained by
$\boldsymbol{g}(X)$. Usually, we want a high $R^2$ to brag about our model. Here, it's exactly the
fraction of the variance that we get to delete:

$$
R^2 = \frac{\boldsymbol{c}^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{c}}{\Var[f(X)]}
$$

<details class="derivation" markdown="1">
<summary>Derivation</summary>

For a vector of slopes, $\boldsymbol{\lambda} \in \mathbb{R}^K$,

$$
\begin{aligned}
&\Var[f(X) - \boldsymbol{\lambda}^\top \boldsymbol{g}(X)] \\
&= \Var[f(X)] - 2 \boldsymbol{\lambda}^\top \boldsymbol{c} + \boldsymbol{\lambda}^\top \boldsymbol{\Sigma} \, \boldsymbol{\lambda}
\end{aligned}
$$

This is a convex quadratic. Setting its gradient to zero gives the normal equations, $\boldsymbol{\Sigma} \boldsymbol{\lambda}^* = \boldsymbol{c}$, which say
that what's left over is uncorrelated with every control. Plugging in $\boldsymbol{\lambda}^* = \boldsymbol{\Sigma}^{-1} \boldsymbol{c}$ leaves $\Var[f(X)] - \boldsymbol{c}^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{c}$.

</details>

**Example.** Back to $\E[e^U]$. We know the mean of every power of $U$, so
$g_k(u) = u^k - \frac{1}{k+1}$. This is polynomial regression:

| Controls | Variance reduction |
|---|---:|
| $U$ | $61\times$ |
| $U, U^2$ | $8{,}700\times$ |
| $U, U^2, U^3$ | $2{,}200{,}000\times$ |

The catch is that you have to estimate the slopes, and each one adds noise. If everything is jointly Gaussian,
fitting $K$ slopes to $M$ samples inflates the variance by $\frac{M-2}{M-K-2}$
([Lavenberg & Welch, 1981](https://doi.org/10.1287/mnsc.27.3.322)). That's nothing when
$K \ll M$ and a catastrophe when $K \approx M$. This is overfitting, and the usual remedies
apply, such as ridge regression
([Geffner & Domke, 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/dead35fa1512ad67301d09326177c42f-Paper.pdf)).[ref]Also, fit the slopes
together. Controls are usually correlated with each other, so if you fit each slope separately, you'll correct for the same bad luck twice.[/ref]

<details class="derivation" markdown="1">
<summary>It's also a reweighting of the samples</summary>

The intercept is linear in the values $f(X^{(m)})$, so we can write it as
$\sum_m w_m \, f(X^{(m)})$, where the weights depend only on the controls, $g_k(X^{(m)})$. If $\boldsymbol{A}$ is the matrix from the code, with rows
$(1, \boldsymbol{g}(X^{(m)})^\top)$, then the weights are

$$
\boldsymbol{w} = \boldsymbol{A} \, (\boldsymbol{A}^\top \boldsymbol{A})^{-1} \boldsymbol{e}_1
$$

where $\boldsymbol{e}_1 = (1, 0, \ldots, 0)^\top$. Since $\boldsymbol{A}^\top \boldsymbol{w} = \boldsymbol{e}_1$, the weights sum to one, and they make
every control's average come out exactly right: $\sum_m w_m \, g_k(X^{(m)}) = 0$. So you can
compute them once and reuse them for as many $f$'s as you like.

</details>

### Don't interpret the slope

Usually, people run a regression to learn about the slope, and the intercept is an afterthought. Here, it's the other way around: **the
intercept is the answer, and the slope is a nuisance.** That's good news, because slopes are hard to interpret.

**Example.** We want a model's pass rate on a big pool of problems. Running the model is expensive, so we run it on a random sample.
But we can look at the whole pool, so we know that half of the problems are hard, and half of them are long. Hard problems tend to be
long: 80% of them are, compared to 20% of the easy ones. Here's how often the model passes:

| | Short | Long |
|---|---:|---:|
| Easy | 80% | 90% |
| Hard | 20% | 30% |

Does length help? *Within* each row, yes: long problems are 10 points easier. But if we ignore difficulty, long problems pass 42% of the time, and short
ones pass 68% of the time, so they look 26 points *harder*. This is [Simpson's paradox](https://en.wikipedia.org/wiki/Simpson%27s_paradox).
Let $f(X)$ be $1$ if the model passes problem $X$, and $0$ if it fails, and use the centered indicators as controls,
$g_1(x) \defeq \boldsymbol{1}[x \text{ is long}] - \frac{1}{2}$ and $g_2(x) \defeq \boldsymbol{1}[x \text{ is hard}] - \frac{1}{2}$:

| Controls | $\lambda^*_1$ (long) | $\lambda^*_2$ (hard) | Variance left |
|---|---:|---:|---:|
| Long | $-0.26$ | | 93% |
| Long, hard | $+0.10$ | $-0.60$ | 70% |

Adding a control flipped the sign of the other one's slope. So which slope is right? If you want to know whether length *helps*, that's a
real problem, and you'd better think about what you left out. But as control variates, **they're both right.** Each is the best you can do
with the controls you have, and the estimate of the pass rate is unbiased with either one. In fact, if all you know is the length, then
$+0.10$ is the *wrong* slope: it's worse than plain Monte Carlo, with 106% of the variance.

<details class="derivation" markdown="1">
<summary>Where does the flip come from?</summary>

Let $Z$ be the group that $X$ belongs to (here, easy or hard). By the law of total covariance,

$$
\begin{aligned}
&\Cov[f(X), g(X)] \\
&= \underbrace{\E\bigl[ \Cov[f(X), g(X) \mid Z] \bigr]}_{\text{within groups}} \\
&\; {}+ \underbrace{\Cov\bigl[ \E[f(X) \mid Z], \, \E[g(X) \mid Z] \bigr]}_{\text{between groups}}
\end{aligned}
$$

The two terms can have opposite signs. In our example, with $g = g_1$, they're $0.016$ and $-0.081$. The total is $-0.065$, and dividing by $\Var[g_1(X)] = \frac{1}{4}$ gives $-0.26$.

</details>

The same goes for the rest of the fine print on regression. If $f$ isn't linear in $g$, or if you left out something important, your
estimate is still fine. It just has more variance than it could have. The regression doesn't have to be *true*. It only has to be useful.

What you can't get wrong is the mean. If $\E[g(X)]$ is really $\delta$, and not zero, then the estimate is off by $-\lambda \, \delta$, and more
samples won't help. **You can be wrong about the slope, but not about the mean.**

## Where do control variates come from?

We need a function whose mean we *know*, and that *predicts* $f$. Here are two general recipes.

### Expand $f$ in a Taylor series

Suppose $X$ is a number and we know its mean, $m_1 \defeq \E[X]$. Expand $f$ around it:

$$
\widehat{f}(x) \defeq f(m_1) + f'(m_1) \, (x - m_1)
$$

The first-order term is a control variate, $g(x) \defeq x - m_1$, and the series even suggests a slope, $f'(m_1)$. If
$X$ is a vector, each coordinate is a control variate, and the slopes are the gradient.

This is a close relative of the [delta method](http://timvieira.github.io/blog/expected-value-of-a-quadratic-and-the-delta-method/),
which approximates $\E[f(X)]$ by $\E[\widehat{f}(X)]$ (usually with a second-order series) and stops there. That's
biased, because it ignores the remainder. Here, we use the samples to estimate the remainder:

$$
\E[f(X)] = \underbrace{\E[\widehat{f}(X)]}_{\text{delta method}} + \underbrace{\E\bigl[ f(X) - \widehat{f}(X) \bigr]}_{\text{Monte Carlo}}
$$

So the answer is unbiased no matter how bad the approximation is. A bad one just costs variance.

**Tangent or regression?** The Taylor slope is the tangent at the mean, which is the best line *near* the mean. The regression
slope is the best line *where the samples are*. For $e^U$, they nearly agree: the tangent's slope is $e^{1/2} \approx
1.65$, the best slope is $1.69$, and they cut the variance by $59\times$ and $61\times$. They come apart when $f$ is
curved and $X$ is spread out. We'll see that happen in the [KL example](#example-estimating-kl-divergence).[ref]The second-order term gives another control variate, $(x - m_1)^2 - \Var[X]$, if we also know the variance. Subtracting both terms cuts the variance for $e^U$ by about $1{,}400\times$. The catch is that each order needs another moment.[/ref]

### Find good groups

If you know how big each group in the population is, then you can use an indicator for each group as a control, like hard and easy in the pass-rate example. The best groups are the ones where $f$ barely varies. [How to Think About Bad Luck](/blog/how-to-think-about-bad-luck/#how-to-see-more-of-your-luck) has more
on how to find them.

## Example: estimating KL divergence

Let's put this to work. We want

$$
\KL(p \,\|\, q) = \E_{X \sim p}\!\left[ \log \frac{p(X)}{q(X)} \right]
$$

where $p$ and $q$ are too big to sum over, but we can sample from $p$ and evaluate both.
Think of language models. In this section, $X \sim p$ unless I say otherwise, and $f(x) \defeq \log \frac{p(x)}{q(x)}$. Averaging samples of $f(X)$
is unbiased, but it's noisy, and it can be negative, which a KL divergence never is.

**What do we know the mean of?** Here's one: the ratio $r(x) \defeq \frac{q(x)}{p(x)}$ has
$\E[r(X)] = \sum_x p(x) \frac{q(x)}{p(x)} = \sum_x q(x) = 1$.[ref]This needs $q(x) = 0$
wherever $p(x) = 0$. Otherwise, $\E[r(X)] < 1$, because the samples never see some of $q$'s mass.
Truncated sampling, such as top-$k$, can cause this.[/ref] So $g(x) \defeq r(x) - 1$ gives us a control
variate, and it's free: we already computed $\log r(X) = -f(X)$.

This is the idea behind an estimator from [John Schulman's blog
post](http://joschu.net/blog/kl-approx.html), known as $k_3$, which is popular in
reinforcement learning from human feedback:

$$
k_3(X) \defeq \underbrace{-\log r(X)}_{f(X)} + \underbrace{r(X) - 1}_{g(X)}
$$

In our notation, $k_3(X)$ is $f(X) - \lambda \, g(X)$ with the slope fixed at $\lambda = -1$. It's
negative because $f(X)$ and $g(X)$ are negatively correlated: when the ratio goes up, $-\log r(X)$ goes down. You know
what to ask: is $-1$ a good slope?

### A tiny language model

To see what happens, let's use language models that are small enough to compute everything exactly.
The base model, $q$, writes movie reviews one token at a time, where each token depends only on the
previous one. (To keep the reviews readable, each token is a whole word.) It's about as likely to pan a movie as to praise it. The "fine-tuned" model, $p$, is the same model, except that every
next-token distribution is tilted toward positive words, by multiplying by $\exp(\beta \cdot \text{score})$
and renormalizing.[ref]This is a bigram model with a vocabulary of about two dozen tokens. The reviews are about 16 tokens long on
average, but there's no limit on their length. Since the model only looks at the previous token, we
can compute means, variances, and covariances of sums over a review with dynamic programming.[/ref] Here are some reviews from $p$ with $\beta = 1$:

> The acting was really charming.

> This movie was brilliant and charming. The plot was so brilliant.

In the scatter plot below, each point is a review, $X^{(m)}$, plotted at $(g(X^{(m)}), f(X^{(m)}))$. The plot has a peculiar feature: since $f(x) = -\log(1 + g(x))$,
*every point is on the same curve*. The only thing that changes with $p$ and $q$ is where on the curve
the points fall.

<div id="cv-kl"></div>
<script defer src="/blog/js/control-variates-kl.js"></script>

### $k_3$ is the tangent line

It's the Taylor recipe, applied to $-\log r$ at the mean, $\E[r(X)] = 1$. The first-order term is $-(r - 1)$, and what's left after subtracting it is exactly $k_3$.[ref]We
can't go to second order, because the mean of $\frac{1}{2}(r(X) - 1)^2$ is $\frac{1}{2} \chi^2(q \,\|\, p)$, which we don't know. ($\chi^2$ is defined below.)[/ref]

In the figure, the curve, $-\log(1 + g)$, has slope $-1$ at $g = 0$. A convex curve is never
below its tangents, so when we slide points along the tangent to the vertical axis, they all land at zero or
above. That's why **$k_3$ is never negative**: $-\log r + (r - 1) \ge 0$ for all $r > 0$. It's also the only slope that guarantees this for every $p$ and
$q$: a line through the origin with any other slope cuts through the curve.

<details class="derivation" markdown="1">
<summary>Why is it the only one?</summary>

For a slope of $-a$ with $a > 0$, each sample contributes $h(r) \defeq -\log r + a \, (r - 1)$. This is convex in $r$, and $h'(r) = -\frac{1}{r} + a = 0$ at $r = \frac{1}{a}$, so

$$
\min_{r > 0} h(r) = \log a + 1 - a \le 0
$$

with equality only when $a = 1$. If $a \le 0$, then $h(r) \to -\infty$ as $r \to \infty$. This is Proposition 7 of
[Amini et al. (2025)](https://arxiv.org/abs/2504.10637).

</details>

**Regression draws the best line through where the points actually are.** With a little tuning,
the points huddle around $g = 0$, where the curve looks like its tangent, so the
two lines agree and $k_3$ is nearly optimal. With more tuning, a few points
have enormous ratios. They pull the regression line flat, but the tangent ignores them and
sends them flying.

**The outliers aren't flukes.** Look at the review with the largest ratio. It's usually a long, negative one.
The tuned model rarely writes those, but the base model writes them all the time, so $r(X^{(m)})$ is huge. We saw the same
thing in real language models
([Amini et al., 2025](https://arxiv.org/abs/2504.10637)), where the outliers were often negative
reviews that the model liked before it was tuned to be positive.

### When does $k_3$ help?

We can work out the best slope for any $p$ and $q$:

$$
\begin{aligned}
\lambda^* &= \frac{\Cov[f(X), g(X)]}{\Var[g(X)]} \\[4pt]
&= - \frac{\KL(p \,\|\, q) + \KL(q \,\|\, p)}{\chi^2(q \,\|\, p)}
\end{aligned}
$$

where $\chi^2(q \,\|\, p) \defeq \E[(r(X) - 1)^2]$ is just another name for $\Var[g(X)]$.

<details class="derivation" markdown="1">
<summary>Derivation</summary>

Since $\E[g(X)] = 0$, the covariance is

$$
\begin{aligned}
\Cov[f(X), g(X)] &= \E[f(X) \, g(X)] \\
&= \E_{X \sim p}\!\left[ r(X) \log \frac{p(X)}{q(X)} \right] \\
&- \E_{X \sim p}\!\left[ \log \frac{p(X)}{q(X)} \right]
\end{aligned}
$$

The second expectation is $\KL(p \,\|\, q)$. In the first, the ratio $r(X)$ turns an
expectation under $p$ into one under $q$, which gives
$\E_{X \sim q}\!\left[ \log \frac{p(X)}{q(X)} \right] = -\KL(q \,\|\, p)$.

</details>

Two things follow from the geometry:

- The covariance is zero only if $p = q$. So, **this control variate always helps, if you use
  the right slope** (and $\chi^2$ is finite).
- We beat plain Monte Carlo when $\lambda$ is between $0$ and $2\lambda^*$. So, **$k_3$ helps
  only if $\lambda^* < -\tfrac{1}{2}$**. Otherwise, it's no better than doing nothing, and usually worse.

Here are the exact variances for our movie reviews: $\Var[f(X)]$ for plain Monte Carlo, $\Var[k_3(X)]$, and $\Var[f(X) - \lambda^* g(X)]$.

<div style="overflow-x:auto" markdown="1">

| $\beta$ | $\KL$ | Monte Carlo | $k_3$ | best slope |
|---:|---:|---:|---:|---:|
| 0.1 | 0.014 | 0.028 | 0.0008 | 0.0008 |
| 0.25 | 0.086 | 0.17 | 0.035 | 0.029 |
| 0.5 | 0.32 | 0.67 | 1.16 | 0.43 |
| 1 | 1.0 | 2.4 | $\infty$ | 2.4 |
| 2 | 2.4 | 6.9 | $\infty$ | 6.9 |

</div>

For small $\beta$, $k_3$ is fantastic. But past $\beta \approx 0.64$, where the KL divergence is only
about $0.5$, **its variance is infinite**. The ratio $r(X)$ is a product with one factor per token. Every extra negative word multiplies
it, and if the ratio grows faster than long reviews become rare, then this sum diverges:

$$
\E[r(X)^2] = \sum_x p(x) \left( \frac{q(x)}{p(x)} \right)^2 = \sum_x \frac{q(x)^2}{p(x)}
$$

The best slope is then zero: the control variate is useless, and regression would tell us to ignore it.

This isn't just a toy problem. [In our paper](https://arxiv.org/abs/2504.10637), we tried $k_3$ on real language models, and it failed in two different ways. On a pair of 7B models, its standard deviation
was the same as plain Monte Carlo's, but its estimate was too low.[ref]One way
that this can happen: if none of your samples have a large ratio, then their average,
$\bar{r} \defeq \frac{1}{M} \sum_m r(X^{(m)})$, is close to zero, and $k_3$ comes out too low by about one. In that experiment, we used half
precision, which may also have played a role. It's worth checking that $\bar{r}$ is close to one before you trust $k_3$.[/ref] On a small model, before and after tuning it to write positive reviews, its standard deviation was over ten times that of plain Monte Carlo, and
the estimated best slope did about the same as plain Monte Carlo.

### Go token by token

The trouble is the product. Can we find a better control variate? A review is a sequence of
tokens, $X = (Z_1, \ldots, Z_T)$, where the length, $T$, is also random.[ref]The last token, $Z_T$, is a special symbol that ends the review.[/ref] Let $R_t$ be the ratio for just the $t$-th token, given the tokens before it, $Z_{\lt t} \defeq (Z_1, \ldots, Z_{t-1})$:

$$
R_t \defeq \frac{q(Z_t \mid Z_{\lt t})}{p(Z_t \mid Z_{\lt t})}
$$

The ratio for the whole review is their product, $r(X) = \prod_{t=1}^T R_t$.

For the same reason as before, each ratio has mean one, given the past:

$$
\E[R_t \mid Z_{\lt t}] = \sum_z p(z \mid Z_{\lt t}) \, \frac{q(z \mid Z_{\lt t})}{p(z \mid Z_{\lt t})} = 1
$$

So each $R_t - 1$ has mean zero, no matter what came before it, and so does their sum:

$$
g_{\text{tok}}(X) \defeq \sum_{t=1}^T (R_t - 1)
$$

It *adds up* the ratios instead of multiplying them. Since $f(X) = -\sum_{t=1}^T \log R_t$ is also a sum, using a slope of $-1$ applies $k_3$ to each token:

$$
f(X) + g_{\text{tok}}(X) = \sum_{t=1}^T \bigl( (R_t - 1) - \log R_t \bigr)
$$

This is still unbiased and never negative, it uses the same numbers, and there's no product left to blow up:

<div style="overflow-x:auto" markdown="1">

| $\beta$ | Monte Carlo | $k_3$ | $k_3$ by token | best slope by token |
|---:|---:|---:|---:|---:|
| 0.1 | 0.028 | 0.0008 | 0.0002 | 0.0002 |
| 0.25 | 0.17 | 0.035 | 0.007 | 0.007 |
| 0.5 | 0.67 | 1.16 | 0.10 | 0.09 |
| 1 | 2.4 | $\infty$ | 1.5 | 1.0 |
| 2 | 6.9 | $\infty$ | 22 | 5.7 |

</div>

The token-by-token version beats the original at every $\beta$. But a slope of $-1$ still goes wrong eventually: at $\beta = 2$, it's worse than plain
Monte Carlo. The best slope never is.
Picking a good $g$ and picking a good slope are different problems, and it pays to solve both. (Press "tokens" in the figure. The points
are no longer on the curve, but they're still above the tangent line.) There's also a [numerical trap](#appendix-a-numerical-trap) to avoid.

## You've seen this before

Once you know the picture, you find it all over the place. Each of these is a choice
of $g$ and a choice of slope. The interesting question is whether it's the *best*
slope.

<div style="overflow-x:auto" markdown="1">

| Method | Control variate | Slope | Best? |
|---|---|---|---|
| Rao-Blackwellization | $f(X) - \E[f(X) \mid S]$ | $1$ | yes |
| [Policy-gradient](/blog/the-likelihood-ratio-gradient/) baseline | $\nabla \log p_\theta(X)$ | the baseline | close, if it's $v(x)$ |
| Self-normalized importance sampling | $w(X) - 1$ | $\widehat{\mu}$ | usually not |
| Post-stratification | group indicators | fitted | as $M \to \infty$ |
| Randomized experiments | luck of the assignment | fitted | as $M \to \infty$ |
| SVRG | the old gradient | $1$ | close, if it's not too old |
| $k_3$ | $r(X) - 1$ | $-1$ | only if $p \approx q$ |

</div>

<details class="derivation" markdown="1">
<summary>Rao-Blackwellization</summary>

Replace $f(X)$ with $\E[f(X) \mid S]$, for some statistic $S = s(X)$.
This is the control variate $f(X) - \E[f(X) \mid S]$ with $\lambda = 1$. Is that the
best slope? Yes! The conditional expectation is itself a projection, so $\Cov\bigl[ \E[f(X) \mid S], \; f(X) - \E[f(X) \mid S] \bigr] = 0$, and we land
exactly on the foot.

</details>

<details class="derivation" markdown="1">
<summary>Self-normalized importance sampling</summary>

In [importance sampling](/blog/importance-sampling/), we want $\E_{X \sim p}[f(X)]$, but we sample $X^{(1)}, \ldots, X^{(M)} \simiid q$ and use the weights $w(x) \defeq p(x)/q(x)$. Since
$\E_{X \sim q}[w(X)] = 1$, we have a free control variate, $w(X) - 1$. Dividing by the sum of the weights
uses it. The self-normalized estimate is

$$
\widehat{\mu} \defeq \frac{\sum_m w(X^{(m)}) \, f(X^{(m)})}{\sum_m w(X^{(m)})}
$$

Multiply through by the denominator, divide by $M$, and rearrange:

$$
\begin{aligned}
\widehat{\mu} &= \frac{1}{M} \sum_{m=1}^M w(X^{(m)}) \, f(X^{(m)}) \\
&- \widehat{\mu} \cdot \frac{1}{M} \sum_{m=1}^M \bigl( w(X^{(m)}) - 1 \bigr)
\end{aligned}
$$

The slope is $\widehat{\mu}$ itself! That's a strange choice, and it's generally
not the best one. If $p$ and $q$ are both normalized, regressing $w(X^{(m)}) \, f(X^{(m)})$ on $w(X^{(m)}) - 1$ typically does
better, except when estimating small probabilities
([Hesterberg, 1995](https://doi.org/10.1080/00401706.1995.10484303)).

</details>

<details class="derivation" markdown="1">
<summary>Post-stratification</summary>

Suppose we know how big each group in the population is. Let $G = \gamma(X)$ be the group that $X$ belongs to, where we know $\Pr[G = j]$ for each group $j$.
Regress on the centered indicators, $\boldsymbol{1}[G = j] - \Pr[G = j]$ (leaving out one group), and the intercept is $\sum_j \Pr[G = j] \, \bar{f}_j$, where $\bar{f}_j$ is the average of $f$ over the samples from group $j$.

</details>

<details class="derivation" markdown="1">
<summary>Randomized experiments</summary>

Give half of the students a new textbook, at random, and compare the two groups' average scores at the end of the year.
Suppose we also have their scores from the *previous* year. The textbook can't have changed those, and the groups were chosen at random, so the difference between the
groups' previous averages has mean zero. Whatever difference we see is luck, so regress it out. This is called regression
adjustment, or CUPED if you work on websites ([Deng et al., 2013](https://exp-platform.com/cuped/)). It doesn't matter if the linear model is
wrong ([Lin, 2013](https://arxiv.org/abs/1208.2301)), because it's the *randomization* that tells us the mean. Without it, you have to trust the model.

</details>

<details class="derivation" markdown="1">
<summary>SVRG</summary>

The stochastic variance-reduced gradient
([Johnson & Zhang, 2013](https://papers.nips.cc/paper/2013/hash/ac1dd209cbcc5e5d1c6e28598e8cbbe8-Abstract.html))
corrects an example's gradient using the same example's gradient at an old iterate, $\widetilde{\theta}$. To minimize $\frac{1}{N} \sum_{n=1}^N \ell_n(\theta)$, draw an example, $J \sim \text{Uniform}\{1, \ldots, N\}$, and use

$$
\nabla \ell_J(\theta) - \Bigl( \nabla \ell_J(\widetilde{\theta}) - \frac{1}{N} \sum_{n=1}^N \nabla \ell_n(\widetilde{\theta}) \Bigr)
$$

The slope is fixed at $1$, which is about right when
the old iterate is close to the current one.

This also connects to momentum. STORM
([Cutkosky & Orabona, 2019](https://arxiv.org/abs/1905.10018)) keeps a running average of gradients, like
momentum, but first corrects the old average with the same example's change in gradient. That
correction is a control variate. Without it, you get ordinary momentum.

</details>

So, if somebody hands you a slope, ask whether it's the foot of the perpendicular. For more on control variates and other variance reduction methods, see
[chapter 8 of Art Owen's book](https://artowen.su.domains/mc/Ch-var-basic.pdf).

## Appendix: a numerical trap

$k_3$ works best when $p$ and $q$ are close, and that's exactly when it's hard to compute. If $\log r(x) = -10^{-4}$, then
$r(x) - 1$ and $\log r(x)$ agree to about four digits, and we subtract one from the other. In single precision,

```python
import numpy as np
x = np.float32(-1e-4)      # log r
(np.exp(x) - 1) - x        # -1.7e-08   negative!
np.expm1(x) - x            #  5.0e-09   correct
```

So much for never being negative. The culprit is `exp(x) - 1`: rounding $r(x)$ to single precision can be off
by as much as $6 \times 10^{-8}$, which is bigger than the answer, about $\tfrac{1}{2} (\log r(x))^2 = 5 \times 10^{-9}$. In our language model with
$\beta = 10^{-5}$, the obvious code overestimates the KL divergence by a factor of over 400. Using `expm1` fixes it.

The subtraction that remains also cancels, but it's not a problem until much closer to zero, where a Taylor series takes over. The log-ratio itself needs care too, since it's the
difference of two log-probabilities. It's better to compute it from the differences of the logits. [Amos (2026)](https://arxiv.org/abs/2611.18511) works
this out for $k_3$ and several other estimators. The same kind of cancellation shows up in the gradient
of the cross-entropy loss ([Barron et al., 2026](https://arxiv.org/abs/2610.31642)) and in PyTorch's KL
divergence, which can come out negative ([Yang et al., 2026](https://arxiv.org/abs/2611.30835)).

## Appendix: an exact KL divergence from three samples

With [several control variates](#more-than-one-control-variate), we can sometimes delete *all* of the variance. If $X \sim p$ is a standard Gaussian, then $g_1(x) = x$ and $g_2(x) = x^2 - 1$
also have $\E[g_1(X)] = \E[g_2(X)] = 0$. If $q$ is *any* other Gaussian, then $\log \frac{p(x)}{q(x)}$ is a
quadratic in $x$, so $R^2 = 1$. **Regression gives the exact KL divergence from three
distinct samples.** Of course, there's a formula in this case, but it shows how much a better
control variate can matter.[ref]This works for any
exponential family, because the log-ratio is linear in the sufficient statistics. The controls
are the sufficient statistics minus their means under $p$.[/ref]
