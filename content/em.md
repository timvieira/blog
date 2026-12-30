title: The Simple Idea Behind EM
date: 2019-11-20
comments: true
status: draft
ai: true
tags: machine-learning, statistics, rant

$$
\newcommand{\ind}[1]{\boldsymbol{1}\left[ #1 \right]}
\newcommand{\defeq}[0]{\overset{\scriptsize\text{def}}{=}}
$$

The expectation maximization algorithm (EM;
[Dempster et al., 1977](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)) is
simple, but poorly explained in my opinion:

 * Explanations are littered with distracting model-specific details and messy
   variational inference notation that make it hard to see the signal in the
   noise.[ref]Many textbook presentations frame EM as iterative lower-bound
     maximization, e.g., following the variational view of
     [Neal & Hinton (1998)](https://link.springer.com/chapter/10.1007/978-94-011-5014-9_12).
     That perspective is valuable&mdash;it's the basis for most convergence
     proofs&mdash;but it front-loads a lot of variational machinery before the
     reader has any intuition for what the algorithm is actually doing.[/ref]

 * In this post, I'll build a bridge between EM and MLE that I think makes
   the algorithm much easier to understand.  No KL divergences, no lower
   bounds, no convergence proofs.

EM is an algorithm for maximum-likelihood estimation when we have "incomplete
observations."  There is an underlying i.i.d. process $\{ X_i \}_{i=1}^n$, which
we do not get to fully observe.  Instead, for each $i$ we observe only that some
constraint holds: $g_i(X_i) = 1$, where $g_i\colon \mathrm{domain}(X) \to \{0,1\}$
is a known function.  The constraint tells us something about $X_i$ without
pinning it down exactly.


Consider the following examples:

1. Complete observation: $g_i(X_i) = \ind{X_i = x_i}$ where $\ind{\cdot}$ is the
   indicator function.

2. Incomplete, interval observation: $g_i(X_i) = \ind{a_i \le X_i < b_i}$ for some
   constants $a_i < b_i$.  We recover the complete case as $a_i$ approaches $b_i$
   for all $i$.[ref]Interval observations are used in estimation for censored
     observations.[/ref]

3. Incomplete, subset observations: we could observe non-empty subsets,
   $\mathcal{X}_i$, of $X$'s domain, $g_i(X_i) = \ind{X_i \in \mathcal{X}_i}$.

4. Incomplete, function observation: $g_i(X_i) = \ind{y_i = f(X_i)}$ for a function $f$ that is not necessarily invertible.
   For example, $X_i$ is a parse tree and we observe only its sentence, $y_i$.  EM for
   context-free grammars is the inside-outside algorithm.


There are many possible forms of incomplete observation (i.e., families of $g$
functions), and each brings its own implementation details.  For example, to
handle intervals we
can use the cumulative distribution function, $F(\cdot; \theta)$, $p(a_i \le X <
b_i) = F(b_i; \theta) - F(a_i; \theta)$.[ref]To support $a_i = b_i$,
you swap in the pdf via a piecewise function when $a_i = b_i$ happens to be observed.[/ref]


The obvious thing to optimize is the **incomplete log-likelihood**
$$
\mathcal{L}(\theta) \defeq \sum_{i=1}^n \log p_\theta( g_i(X_i) = 1 ) = \sum_{i=1}^n
\log \sum_{x \in \mathcal{X} } p_\theta(x) g_i(x)
$$

We can often optimize $\mathcal{L}$ directly with gradient-based methods.
However, $\mathcal{L}$ is generally nonconvex, so gradient methods only find
local optima.  EM is an alternative optimization strategy with its own
convergence guarantees.

EM is based on a chicken-and-egg type of story:

 1. If we had the complete data, we could estimate $\theta$ via MLE.

 2. If we had $\theta$, we could complete the data using the model's
    distribution over the missing values.

That's basically what EM does.  Start with an initial guess of
$\theta$,[ref]Alternatively, one can initialize with a guess of the data
completions and reorder the two steps below "M-E" rather than
"E-M."[/ref] then alternate:

 * **E-step:** Use the current model $p_\theta$ to "complete" the data in a manner
   consistent with the observations.  That is, form a distribution over what
   the complete data could have been, given what we observed.

 * **M-step:** Re-fit the model to that completed data.

Repeat until convergence.


## Monte Carlo EM

Consider a slightly dumbed-down version of EM, called Monte Carlo EM (MCEM).

MCEM iteratively fills in (**imputes**) the missing data by sampling completions
from the current model $\theta$.

- **E-step:** Sample a completion for each $i$:
  $\widehat{x}_i \sim p_{\theta}(\cdot \mid g_i(X_i) = 1)$.
  This gives us a "complete" dataset that satisfies the observed constraints.

- **M-step:** Compute the MLE of $\theta$ on the completed dataset
  $\{ \widehat{x}_i \}_{i=1}^n$.[ref]I'm using MCEM as a way to think about EM, not
    recommending that you run it.  If you did, the estimate would keep jittering
    instead of settling down.  One remedy is to keep the old completions and fit to
    all of them.  This is follow-the-leader, the same strategy as DAgger
    ([Ross et al., 2011](https://arxiv.org/abs/1011.0686)): the training data
    depends on the current model, so train on everything gathered so far.
    Gradually discounting the early completions, which came from a bad $\theta$,
    gives stochastic approximation EM
    ([Delyon et al., 1999](https://doi.org/10.1214/aos/1018031103)), which is what the
    animations below do so that they settle down.[/ref]

Note that sampling from $p_{\theta}(\cdot \mid g_i(X_i) = 1)$ is not
necessarily easy&mdash;it requires sampling from the posterior under the current
model, which is often the hard part of EM regardless of the variant.  The point
of MCEM is not that it is easier to *implement*, but that it is easier to *think
about*: once you have the samples, the M-step is just ordinary MLE on a complete
dataset&mdash;exactly the same code you'd write if you had observed the data
directly.  This cleanly separates the conceptual story (complete the data, then
fit) from the mathematical machinery.

## Example: running times with a time limit

Suppose we want to know the average running time of an algorithm, but we stop each run at
a time limit, $c$.  Here, $X_i$ is how long run $i$ would have taken.  If the run finishes,
we observe $X_i$ completely.  If it doesn't, we know only that $X_i > c$, which is an interval
observation with $a_i = c$ and $b_i = \infty$.  What should we do with the runs that timed
out?  Throwing them away underestimates the average, and so does pretending that they
finished at $c$.

To keep it simple, suppose that running times are exponentially distributed with mean $\mu$,
so $\theta = \mu$.  (We'll try another distribution [below](#the-model-matters).)

- **E-step:** <span data-cap="e">Sample a finishing time for each run that timed out</span>, given that it takes longer
  than $c$.  The exponential distribution is memoryless, so this is just $c$ plus a fresh
  sample with mean $\mu$.

- **M-step:** <span data-cap="m">Set $\mu$ to the average of all the finishing times</span>, observed and imputed.

In the figure, time is on a log scale, which makes the model a hill with its peak at $\mu$.[ref]The hill is
the density of $\log X_i$, which is $\frac{x}{\mu} e^{-x/\mu}$ at $\log x$.  It depends only on $x/\mu$, so on a log scale, changing $\mu$ slides it without changing its shape.[/ref]

<div id="cap-figure"></div>

The model is bootstrapping: it learns partly from its own predictions.  Each time it predicts
that the capped runs take longer, the average goes up, so the next predictions are longer
still.  This doesn't run away, because the runs that finished hold it back.

In this case, we can work out where EM ends up.  If we use the average instead of a
sample, each run that timed out is filled in with $c + \mu$.  The estimate
stops changing when $\mu$ is the average of the filled-in data, and solving for $\mu$ gives
$$
\mu = \frac{\text{total time spent running}}{\text{number of runs that finished}}
$$
The runs that timed out count toward the time, but not toward the number of runs.

### The model matters

Nobody saw what happens after the time limit.  Everything that we say about it comes from the
model, so it matters which one we pick.  Real running times often have a longer tail than an
exponential, e.g., $\log X_i$ might be Gaussian, which makes $X_i$ **log-normal**.  Switch the
model under [the race](#cap-figure) from <a href="#cap-figure" data-model="expo">exponential</a> to
<a href="#cap-figure" data-model="logn">log-normal</a>: the runs are the same, but the predictions change, and so does the average.

The exponential has one parameter, so all it can do is slide its hill.  The log-normal has two: the mean
$m$ and the standard deviation $s$ of $\log X_i$, so $\theta = (m, s)$.  Its hill can slide *and* stretch.  That lets the finished
runs say something about how long the tail is.

The algorithm hardly changes.  The E-step samples from the new model's tail beyond $c$.  The
M-step fits a Gaussian to the logs of the finishing times.  There's no formula for where it ends
up this time, so we really do need to iterate.

Here's what the two models say about 200,000 simulated runs.  They're actually log-normal, and 34% of them timed
out, at $c = 1.5$.

| | Finish by $c$ | Average time | Take longer than 10 |
|---|---:|---:|---:|
| Exponential | 64% | 1.47 | 0.1% |
| Log-normal | 66% | 1.65 | 1.1% |
| **The truth** | 66% | 1.65 | 1.1% |

They nearly agree about what we can see, and they disagree by a factor of nine about what we can't.  EM
can't tell you which one is right.  It finds the best version of the model that you gave it, and then that
model fills in the rest.  To check the model past the limit, you have to let some runs go past the limit.

### Don't just fill in the average

With the exponential, filling in the average gave us exact EM.  That's a lucky accident.  It works
because $\log p_\theta(x)$ is linear in $x$.  In general, the M-step needs the average of
$\log p_\theta(x)$, which is not $\log p_\theta$ of the average.  For the log-normal, that means the averages of $\log x$ *and*
$(\log x)^2$, given that $x > c$.

If you fill in a single best guess instead, you're claiming to know exactly how long each run
would have taken, and the estimate goes wrong:

| What the E-step fills in | Average time |
|---|---:|
| the average time | 1.98 |
| the average log time | 1.50 |
| **a sample** | 1.65 |
| **the whole distribution** (exact EM) | 1.65 |

The first one can even run away.  If we lower the limit to $c = 1$, so that half of the runs time
out, its estimate goes to infinity.  Sampling just works, and we didn't have to think about it.  That's why I like to think of EM as
MCEM.

## Example: a mixture of two Gaussians

Suppose each $X_i$ is a pair: a color, which is red with probability $\pi$ and blue
otherwise, and a position, drawn from $\mathcal{N}(\mu_{\text{red}}, 1)$ or
$\mathcal{N}(\mu_{\text{blue}}, 1)$ depending on the color.  We observe only the
position $v_i$, so this is a function observation: $f$ throws away the color.  The
parameters are $\theta = (\pi, \mu_{\text{red}}, \mu_{\text{blue}})$.

- **E-step:** <span data-em="e">Sample a color for each point</span>, which is red with probability
  $$
  \frac{\pi \, \mathcal{N}(v_i; \mu_{\text{red}}, 1)}{\pi \, \mathcal{N}(v_i; \mu_{\text{red}}, 1) + (1-\pi) \, \mathcal{N}(v_i; \mu_{\text{blue}}, 1)}
  $$

- **M-step:** <span data-em="m">Fit the model to the colored points</span>: $\mu_{\text{red}}$ is the average position of
  the red points, $\mu_{\text{blue}}$ is the average position of the blue points, and $\pi$
  is the fraction of points that are red.

<div id="em-figure"></div>
<script defer src="/blog/js/play-bar.js"></script>
<script defer src="/blog/js/em.js"></script>

## From MCEM to EM

We could take more than one sample per $i$ in the E-step.  If we took
infinitely many samples, we would recover what traditional EM does.  In particular,
traditional EM uses the complete distribution, $q_i$, when it is tractable to do
so.  In other words, rather than sampling from $p_{\theta}(\cdot \mid
g_i(X_i) = 1)$, we use the distribution directly in the M-step to reduce the approximation error.

Using the full distribution introduces some ugly notation that hides the signal.
It also requires extending the M-step to compute expectations over complete
datasets, rather than just fitting a single dataset:
$$
\theta \leftarrow \underset{\theta'}{\operatorname{argmax}} \sum_{i=1}^n \mathbb{E}_{x \sim q_i}\left[ \log p_{\theta'}(x) \right],
\qquad q_i(x) \defeq p_\theta(x \mid g_i(X_i) = 1)
$$
This is just MLE with fractional counts.  In the mixture example, a point that is red with
probability $0.7$ counts as $0.7$ of a red point and $0.3$ of a blue one.  Leveraging the distribution
is generally an efficiency win (no sampling error, no need for many samples), so
it is worth doing when tractable.  But the conceptual content is the same: EM is
just MCEM with sampling replaced by exact expectations.

The M-step doesn't have to be solved optimally, either.  Any $\theta'$ that improves on
$\theta$ in the M-step also improves $\mathcal{L}$, so we can stop early, e.g., after a few
gradient steps.  This is called generalized EM.  If we take just one gradient step, it's
gradient ascent on $\mathcal{L}$.[ref]The gradient of the M-step's objective with respect to
$\theta'$, evaluated at $\theta' = \theta$, is exactly $\nabla \mathcal{L}(\theta)$.[/ref]

## Example: learning to reason

How do we train a language model to reason using questions whose answers we can check, but
without worked solutions?  Here is an idealized version of STaR
([Zelikman et al., 2022](https://arxiv.org/abs/2203.14465)).[ref]The practical magic: STaR
starts from a prompt with a few worked examples.  It decodes greedily instead of sampling,
so it tries each question once.  If that fails, it tries again with the correct answer as a
hint, which is not a sample from the posterior.  Questions that it still gets wrong are left
out of that round.  Each round fine-tunes the original model, rather than the latest
one.[/ref]  In this case, $X_i$ is a
rationale followed by an answer to question $i$, and $g_i$ checks whether the answer is
correct; there may be more than one correct answer, and many ways to reach each one.  (Everything is conditioned on the question, which I'll leave implicit.)

- **E-step:** <span data-star="e">Sample rationales, and keep those that reach a correct answer</span>.  This is
  rejection sampling from $p_\theta(\cdot \mid g_i(X_i) = 1)$.

- **M-step:** <span data-star="m">Fine-tune on the ones we kept</span>.  This is MLE on the completed data, and we
  don't solve it optimally.

<div id="star-figure"></div>

This is also reinforcement learning with a reward of $1$ for a correct answer and $0$
otherwise:
$$
\nabla_\theta \log p_\theta(g_i(X_i) = 1) = \frac{\mathbb{E}_{x \sim p_\theta}\left[ g_i(x) \, \nabla_\theta \log p_\theta(x) \right]}{p_\theta(g_i(X_i) = 1)}
$$
The numerator is the policy gradient, and the denominator is the probability of answering
correctly.  So EM maximizes the *log* of the success probability, which puts more weight on
the hard questions.[ref]The connection between this kind of training and EM is
spelled out by [Singh et al. (2023)](https://arxiv.org/abs/2312.06585), and EM for
reinforcement learning goes back to
[Dayan & Hinton (1997)](https://doi.org/10.1162/neco.1997.9.2.271).[/ref]

## Takeaway

EM is often presented as a variational lower-bound algorithm, which is useful for
proving convergence but obscures the core idea.  The core idea is simple: if you
knew the complete data you'd just do MLE; if you knew the parameters you could
fill in the missing data.  EM alternates between these two steps.  MCEM makes
this especially transparent&mdash;not because sampling is easy, but because
thinking in terms of "sample then fit" strips away the notational overhead and
reveals the simple structure underneath.