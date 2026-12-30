title: The Simple Idea Behind EM
date: 2019-11-20
comments: true
status: draft
ai: true
tags: machine-learning, statistics, rant

<macros>
\newcommand{\defeq}[0]{\overset{\scriptsize\text{def}}{=}}
\newcommand{\Prob}{\operatorname{Pr}}
</macros>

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
we do not get to fully observe.  Instead, for each $i$ we observe $Y_i = f(X_i)$, where $f$
is a known function that may throw information away.  Seeing that $Y_i = y_i$ tells us
something about $X_i$ without pinning it down exactly: it's one of the $x$ for which
$f(x) = y_i$.

We want to fit a model, $p_\theta(x)$.  I'll write $\Prob_\theta[\cdot]$ for the probability of an event when each $X_i \sim p_\theta$, e.g.,
$\Prob_\theta[X_i = x] = p_\theta(x)$.

Consider the following examples:

1. **Complete observations:** $f(x) = x$ throws nothing away.

2. **A time limit:** we stop at time $c$, so $f(x) = \min(x, c)$.  If we see $c$, all we know is
   that $X_i \ge c$.

3. **Rounding:** $f$ tells us only which interval $X_i$ is in, $a_i \le X_i \lt b_i$.

4. **Clustering:** $X_i$ is a point and the cluster that it came from, and $f$ throws away the cluster.

5. **Parsing:** $X_i$ is a parse tree, and $f$ keeps only its sentence.

6. **Reasoning:** $X_i$ is a rationale followed by an answer, and $f$ keeps only whether the answer is correct.

If the observations are noisy, make the noise part of $X_i$.  In general, $X_i$ should include everything that
affects what we get to see.[ref]It's tempting to say that we just learn that $X_i$ is in some
set, but it matters how the set was picked.  In the [Monty Hall problem](https://en.wikipedia.org/wiki/Monty_Hall_problem), you pick door 1, and the host
opens door 3 to show that the prize isn't there.  If all you learned is that the prize is behind door 1 or
door 2, it would be 50/50.  But the host knows where the prize is, and he never opens your door.  So $X_i$ has to be
the prize's door *and* the door that he opens, and $f$ throws away the first one.  Then the prize is behind door 2
with probability 2/3 (if he picks at random when he has a choice).  When you can safely ignore how the set was picked, the data are called *coarsened at random*
([Heitjan & Rubin, 1991](https://doi.org/10.1214/aos/1176348396)).[/ref]

Each $f$ brings its own implementation details.  For example, to handle intervals we
can use the cumulative distribution function, $F(\cdot; \theta)$, $\Prob_\theta[a_i \le X_i \lt
b_i] = F(b_i; \theta) - F(a_i; \theta)$.
The same difference, along with the inverse of $F$, lets us [sample from the interval](/blog/generating-truncated-random-variates/).

The obvious thing to optimize is the **incomplete log-likelihood**[ref]When $Y_i$ is continuous, read $\Prob_\theta[Y_i = y_i]$ as a density.
With a time limit, it's a bit of both: a density for the runs that finished, and a probability for those that didn't.  If $X_i$
is continuous, the sum may be an integral.[/ref]
$$
\mathcal{L}(\theta) \defeq \sum_{i=1}^n \log \Prob_\theta[Y_i = y_i] = \sum_{i=1}^n
\log \sum_{x \colon f(x) = y_i} p_\theta(x)
$$

We can often optimize $\mathcal{L}$ directly with gradient-based methods.
However, $\mathcal{L}$ is generally nonconvex, so gradient methods only find
local optima.  EM is an alternative optimization strategy with its own
convergence guarantees.

EM is based on a chicken-and-egg type of story:

 1. <span data-egg="hatch">If we had the complete data, we could estimate $\theta$</span> via MLE.

 2. <span data-egg="lay">If we had $\theta$, we could complete the data</span> using the model's
    distribution over the missing values.

<div id="egg-figure"></div>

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
  $\widehat{x}_i \sim \Prob_\theta[X_i = \cdot \mid Y_i = y_i]$.
  This gives us a "complete" dataset that agrees with everything we observed.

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

Note that sampling from $\Prob_\theta[X_i = \cdot \mid Y_i = y_i]$ is not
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
we observe $X_i$ completely.  If it doesn't, we know only that $X_i \ge c$.  That is, we observe
$Y_i = \min(X_i, c)$.  What should we do with the runs that timed
out?  Throwing them away underestimates the average, and so does pretending that they
finished at $c$.

To keep it simple, suppose that running times are exponentially distributed with mean $\mu$,
so $\theta = \mu$.  (We'll try another distribution [below](#the-model-matters).)

- **E-step:** <span data-cap="e">Sample a finishing time for each run that timed out</span>, given that it takes longer
  than $c$.  The exponential distribution is memoryless, so this is just $c$ plus a fresh
  sample with mean $\mu$.

- **M-step:** <span data-cap="m">Set $\mu$ to the average of all the finishing times</span>, observed and imputed.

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

The exponential has one parameter, its average $\mu$, so its spread is always tied to its average.  The log-normal has two,
$\theta = (\mu, s)$, where $s$ is the standard deviation of $\log X_i$.  It can change its shape as well as
its average, so the finished runs get to say something about how long the tail is.

The algorithm hardly changes.  The E-step samples from the new model's tail beyond $c$.  The
M-step fits a Gaussian to the logs of the finishing times, with mean $m$ and standard deviation $s$, which makes the
average $\mu = e^{m + s^2/2}$.  There's no formula for where it ends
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
position, $y_i$: $f$ throws away the color.  The
parameters are $\theta = (\pi, \mu_{\text{red}}, \mu_{\text{blue}})$.

- **E-step:** <span data-em="e">Sample a color for each point</span>, which is red with probability
  $$
  \frac{\pi \, \mathcal{N}(y_i; \mu_{\text{red}}, 1)}{\pi \, \mathcal{N}(y_i; \mu_{\text{red}}, 1) + (1-\pi) \, \mathcal{N}(y_i; \mu_{\text{blue}}, 1)}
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
so.  In other words, rather than sampling from $\Prob_\theta[X_i = \cdot \mid
Y_i = y_i]$, we use the distribution directly in the M-step to reduce the approximation error.

Using the full distribution introduces some ugly notation that hides the signal.
It also requires extending the M-step to compute expectations over complete
datasets, rather than just fitting a single dataset:
$$
\theta \leftarrow \underset{\theta'}{\operatorname{argmax}} \sum_{i=1}^n \mathbb{E}_{X \sim q_i}\left[ \log p_{\theta'}(X) \right]
$$
where $q_i(x) \defeq \Prob_\theta[X_i = x \mid Y_i = y_i]$.  This is just MLE with fractional counts.  In the mixture example, a point that is red with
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
rationale followed by an answer to question $i$, and $f_i$ throws away everything except whether the answer is
correct: $Y_i = f_i(X_i)$ is $1$ if it is, and $0$ if it isn't.  There may be more than one correct answer, and many ways to reach each one.
We want correct answers, so we fit the model as if we had observed $Y_i = 1$ for every question.  (Everything is conditioned on the question, which I'll leave implicit.)

- **E-step:** <span data-star="e">Sample rationales, and keep those that reach a correct answer</span>.  This is
  rejection sampling from $\Prob_\theta[X_i = \cdot \mid Y_i = 1]$.

- **M-step:** <span data-star="m">Fine-tune on the ones we kept</span>.  This is MLE on the completed data, and we
  don't solve it optimally.

<div id="star-figure"></div>

This is also reinforcement learning with a reward of $1$ for a correct answer and $0$
otherwise:
$$
\nabla_\theta \log \Prob_\theta[Y_i = 1] = \frac{\mathbb{E}_{X \sim p_\theta}\left[ f_i(X) \, \nabla_\theta \log p_\theta(X) \right]}{\Prob_\theta[Y_i = 1]}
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