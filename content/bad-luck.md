title: How to Think About Bad Luck
date: 2026-12-30
comments: true
status: draft
ai: true
tags: statistics, sampling, Monte-Carlo, variance-reduction, reinforcement-learning, interactive

<macros>
\newcommand{\E}{\operatorname{\mathbb{E}}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\Cov}{\operatorname{Cov}}
\newcommand{\KL}{\operatorname{KL}}
\newcommand{\defeq}[0]{\overset{\scriptsize\text{def}}{=}}
\newcommand{\simiid}[0]{\overset{\tiny\text{i.i.d.}}{\sim}}
</macros>

You test two language models. Each one gets its own 10 tasks, drawn at random from a big pool. Model A passes 48% of them, and Model B passes 62%. Is B better?

Here's how often each model passes, for the two kinds of tasks in the pool:

| | Model A | Model B |
|---|---:|---:|
| Easy (half of the pool) | 90% | 80% |
| Hard (the other half) | 30% | 20% |

A is better at *both*. But A happened to draw 3 easy tasks, and B drew 7. With those draws, 48% and 62% are just what you'd expect.[ref]$0.3 \cdot 90\% + 0.7 \cdot 30\% = 48\%$, and $0.7 \cdot 80\% + 0.3 \cdot 20\% = 62\%$.
These are averages; with 10 tasks, the actual scores would be multiples of 10%.[/ref] And it's not a freak accident: one sample in six has 3 easy tasks or fewer.

Every number that we compute from a sample is part truth and part luck. Usually, we treat the luck as one big blob, put an error bar on it, and wait for it to
go away. But you can often do better than that, because **you can see some of your luck.** You know that half of the pool is easy, so you know that A got a bad draw. This post is about what to do next.

The boxes that fold open have derivations and detours, and you can skip them all.

## Where does the luck come from?

Each round has two random variables:

- the prompt, $X$, which states a task drawn from the pool;
- the model's attempt, $Y$, which is drawn from $p_\theta(\cdot \mid X)$.

The reward is a function of both: $r(x, y)$ is $1$ if $y$ is a right answer to $x$, and $0$ if it's wrong.
Two averages matter. The *pass rate* of $x$ is the probability that the current model
solves it, and $\mu$ is the overall pass rate:

$$
\begin{aligned}
v(x) &\defeq \E[r(X, Y) \mid X = x] \\
\mu &\defeq \E[r(X, Y)] = \E[v(X)]
\end{aligned}
$$

We want to know $\mu$. How far one reward lands from it splits into two kinds of luck:

$$
\begin{aligned}
r(X, Y) - \mu &= \underbrace{v(X) - \mu}_{\text{luck of the draw}} \\
&+ \underbrace{r(X, Y) - v(X)}_{\text{luck of the attempt}}
\end{aligned}
$$

The first depends only on $X$: were you dealt an easy task or a hard one? The second is how you did *with the task you were dealt*.
They're uncorrelated, so their variances add up (this is the law of total variance):

$$
\begin{aligned}
\Var[r(X, Y)] &= \underbrace{\Var[v(X)]}_{\text{draw}} \\
&+ \underbrace{\E[v(X) \, (1 - v(X))]}_{\text{attempt}}
\end{aligned}
$$

For Model A, the total is $0.24$: the draw contributes $0.09$, and the attempt contributes $0.15$. So the draw is 38% of the noise.

Splitting the luck is useful because the parts are different. You can *see* the luck of the draw, because you know what's in the pool. You can't see the luck of the attempt: if the model fails an easy task, you
can't tell whether it was unlucky. But you can try it again.

## How unlucky was I?

Suppose that we know the pass rate of each task that we drew. Then the average of $v(X)$ over the sample is what we should have expected to score, and we can compare it to $\mu$. For Model A, that's 48% compared to 60%, so
the draw was worth 80% of a normal one. For Model B, it's 62% compared to 50%, or 124%.

There's a nice way to read those numbers. Let $p(x)$ be the pool, and let $p(x \mid \text{pass})$ be the distribution over tasks *given that the attempt passed*. By Bayes' rule,

$$
\frac{p(x \mid \text{pass})}{p(x)} = \frac{v(x)}{\mu}
$$

The average of this ratio over the sample is how lucky the draw was. So, **a lucky draw is one that looks like it came from the successes.** Model A passes easy tasks three times as often as hard ones, so 75% of its successes are easy.
Each easy task counts for $1.5$, and each hard one counts for $0.5$. With 3 easy tasks and 7 hard ones, that averages out to $0.8$.

A sample can be strange without being lucky or unlucky. If you happen to draw a lot of tasks about sailing, and the model is no better or worse at those, then the ratio is $1$, and it doesn't matter.

The attempt has a ratio, too, and together they split the reward into two factors:

$$
\frac{r(x, y)}{\mu} = \underbrace{\frac{v(x)}{\mu}}_{\text{draw}} \cdot \underbrace{\frac{r(x, y)}{v(x)}}_{\text{attempt}}
$$

So luck can add up, as in the last section, or multiply, as it does here. [They're two views of the same thing](/blog/imitate-your-successes-or-maximize-your-reward/#appendix-luck-both-ways).

Of course, we usually don't know $v(x)$. We'll come back to [how to estimate it](#how-to-see-more-of-your-luck).

<details class="derivation" markdown="1">
<summary>How is this related to typicality?</summary>

In information theory, a sample is *typical* if it looks like the distribution that it came from. Let $\widehat{p}$ be the empirical distribution of the sample. One way to measure how strange it is is

$$
\chi^2(\widehat{p} \,\|\, p) \defeq \sum_x \frac{(\widehat{p}(x) - p(x))^2}{p(x)}
$$

But strange isn't the same as unlucky. The luck in the average of any function, $f$, is

$$
\begin{aligned}
&\sum_x \widehat{p}(x) \, f(x) - \E[f(X)] \\
&= \underbrace{\rho}_{\text{aligned?}} \cdot \underbrace{\sqrt{\Var[f(X)]}}_{\text{does } f \text{ vary?}} \cdot \underbrace{\sqrt{\chi^2(\widehat{p} \,\|\, p)}}_{\text{strange?}}
\end{aligned}
$$

where $\rho$ is the correlation of $f(X)$ and $\widehat{p}(X)/p(X)$ under $X \sim p$. For Model A's draw, $f = v$, and we get $-1 \cdot 0.3 \cdot 0.4 = -0.12$. Those are the 12 points that it lost.

There's also a weaker definition of typical: the average of $-\log p(X)$ should be close to its mean, the entropy. That's one kind of luck that you can see, but it misses ours. The pool is half easy and half hard, so every sequence of easy
and hard has the same probability. By this definition, 10 easy tasks in a row are perfectly typical.

</details>

## Five things to do about luck

Suppose that we can afford 64 attempts, and we want to know Model A's pass rate, which is really 60%:

| | What to do | Estimate |
|---|---|---:|
| | Nothing | $60 \pm 6.1\%$ |
| [Wait it out](#wait-it-out) | make 256 attempts | $60 \pm 3.1\%$ |
| [Prevent it](#prevent-it) | use 32 easy tasks and 32 hard ones | $60 \pm 4.8\%$ |
| [Correct for it](#correct-for-it) | adjust for how many were easy | $60 \pm 4.8\%$ |
| [Average over it](#average-over-it) | know the odds of passing each task | $60 \pm 3.8\%$ |

(The $\pm$ is one standard deviation.) The fifth, [sharing it](#share-it), is for when you compare two things.

### Wait it out

This always works, and it's slow. The variance is $\frac{1}{M}$ times what it is for one sample, so to halve the error, you need four times as many samples.

It also only works on the luck that you're resampling. Suppose that you make $M$ attempts at each of $N$ tasks. The variance of the average is

$$
\frac{1}{N} \underbrace{\Var[v(X)]}_{\text{draw}} + \frac{1}{N M} \underbrace{\E[v(X) \, (1 - v(X))]}_{\text{attempt}}
$$

More attempts only help with the second part. If you use your 64 attempts on just 8 tasks, 8 times each, then the error isn't $\pm 6\%$. It's $\pm 12\%$.

### Share it

If you're comparing two models, **give them the same tasks**. If the tasks are easy, they're easy for both, and the luck of the draw cancels when you subtract. With 100 tasks each, Model B beats Model A
7% of the time if they get their own tasks, and 3% of the time if they share.

Card players know all about this. In duplicate bridge, every team plays the same hands, and you're
scored against the others who held your cards. Nobody gets credit for being dealt aces.

This is also called pairing, or using common random numbers. It's the first thing to try: it's usually free, and you don't even need to know which tasks are easy.

### Prevent it

If you know that half of the pool is easy, don't leave it to chance: draw half of your sample from the easy tasks, and half from the hard ones. This is called stratified sampling. The luck of how many easy tasks you get is gone,
and what's left is the luck *within* each group.

### Average over it

If you know the odds, you don't have to roll the dice. Suppose that the tasks are multiple choice. Instead of sampling an answer and checking it, add up the probability that the model gives to the right answer. That's $v(X)$, and it has no luck of the attempt left in it.

In general, if you can work out the average of one source of luck exactly, given everything else, then do it. This is called [Rao-Blackwellization](/blog/control-variates-are-just-linear-regression/#youve-seen-this-before), and it never increases the variance. A cheaper version is to try
again a few times, and average.

### Correct for it

Sometimes, the sample is already drawn. You can still see that it had 3 easy tasks, and not 5. Let $\bar{g}$ be the share of easy tasks minus the half that you expected. Easy tasks are worth 60 points more than hard ones, so
take back $0.6 \, \bar{g}$:

| | Model A | Model B |
|---|---:|---:|
| Easy tasks | 3 of 10 | 7 of 10 |
| Average reward | 0.48 | 0.62 |
| $\bar{g}$ | $-0.2$ | $+0.2$ |
| Corrected | 0.60 | 0.50 |

Now, A wins, and the corrected scores are exactly the true pass rates. In our example, correcting does as well as preventing. In general, it's a little worse, because you have to estimate how much an easy task is worth.
But it works after the fact, and it works for any luck that you can see, not just groups.

This is called a **control variate**, and it's secretly linear regression: regress the reward on $g(X)$, a function whose mean you know (here, whether the task is easy), and report the intercept. The slope says how much to correct.
[Another post](/blog/control-variates-are-just-linear-regression/) has the math and a picture. The main thing to know is that **you can be wrong about how much to correct, but not about what's normal.** If $0.6$ is off, then the corrected
score is noisier than it could be, but it's still right on average. If the pool isn't really half easy, then it's just wrong.

## How to see more of your luck

What if nobody labeled the tasks as easy or hard? Then make your own groups. The best groups are the ones where the pass rate barely varies *within* each group, because that's the luck that's left after you correct. In other words,
**group by your best guess of the pass rate.** Take anything cheap that predicts it, sort by it, and cut it into bins.[ref]This is what a regression tree does. At each step, it makes the split that most reduces the variance within the groups.[/ref]

A few groups are plenty. Suppose that the pass rates are spread evenly between $0$ and $1$, and that your guess is perfect. Then $J$
equal bins remove $1 - \frac{1}{J^2}$ of the luck of the draw: 75% with two groups, and 96% with five.

Where do you get a guess? You could use how often some other model passes, or you could **ask the model itself.** It has already read the prompt, so look at its hidden state after the last token. A linear probe on that can predict whether the model
is about to succeed, better than the length of the prompt or its words can ([Lugoloobi et al., 2026](https://arxiv.org/abs/2602.09924)). You can compute it for the whole pool, because you don't have to generate anything. And you don't have to trust it: if the probe is useless, then the slope will be close to zero.

## How to fool yourself

Correcting for luck is a great way to talk yourself into something. Here are some ways that it goes wrong:

- **You only look for bad luck when you lose.** If you'd have accepted the result when it went your way, then you're not removing luck, you're choosing it. Decide how you'll correct before you see the result, and correct the good luck, too.
- **You go looking for it in the same sample.** If you search enough groups, some of them will look different by luck, and then
  you'll correct for bad luck that never happened.[ref]I simulated 200 meaningless groupings, each splitting 40 samples at random. Picking the one with
  the biggest gap in the average reward, and correcting for it, had about 18% *more* variance than plain Monte Carlo.[/ref] Use other samples to find the groups.
- **It wasn't luck.** If someone *always* gives A the harder tasks, then it's not bad luck, it's bias. The pool that A draws from isn't half easy, and more samples won't help.[ref]You could fix that by centering $g$ on the mix that A was given, but then you'd be estimating its pass rate on that mix. To compare the
  two models, you have to correct them both to the *same* mix, and then the regression has to be right, because it's no longer
  just removing noise.[/ref]
- **You haven't seen the luck yet.** If something rare has a huge effect, then your sample looks calm until it doesn't. This happens when you [estimate a KL divergence](/blog/control-variates-are-just-linear-regression/#example-estimating-kl-divergence).
- **You threw out the signal.** That one gets its own section.

## Luck in reinforcement learning

Baselines are usually introduced as a trick that you need to make REINFORCE work: subtract the average
reward, the variance goes down, moving on. I think that undersells them. A baseline is an answer to
a serious question: **how much of that reward was luck?**

Suppose we're training a language model on tasks whose answers we can check. The tasks are a mixed bag: some
are easy, some are hard, and a few are impossible, because the question is broken or the answer key is
wrong.

### Which luck is noise?

The policy gradient samples a task, samples an attempt, and nudges the model toward the attempt if it did
well:

$$
r(X, Y) \; \nabla \log p_\theta(Y \mid X)
$$

The model learns from comparing its attempts: this one worked, and that one didn't. So the luck of the
*attempt* is where the information is. The luck of the *draw* tells the model nothing about which attempts are good.
It just makes everything it tried on an easy task look brilliant, and everything it tried on a hard one
look foolish.

So take it out. On every task, the score, $\nabla \log p_\theta(Y \mid X)$, has mean zero, so it's a [control variate](/blog/control-variates-are-just-linear-regression/), and *each task can have its own slope*, $b(x)$:

$$
\bigl( r(X, Y) - b(X) \bigr) \; \nabla \log p_\theta(Y \mid X)
$$

With $b(x) = v(x)$, we grade the attempt against what we expected on *this* task. With one constant, $b(x) = \mu$, for every task, we grade it
against what we expected on a *typical* task, and the luck of the draw stays in.

<details class="derivation" markdown="1">
<summary>Why is the mean zero, and what does the wrong baseline cost?</summary>

The probabilities always sum to one, so their gradients sum to zero:

$$
\begin{aligned}
&\E[\nabla \log p_\theta(Y \mid X) \mid X = x] \\
&= \sum_y p_\theta(y \mid x) \, \frac{\nabla p_\theta(y \mid x)}{p_\theta(y \mid x)} \\
&= \nabla \sum_y p_\theta(y \mid x) = \nabla 1 = 0
\end{aligned}
$$

The geometry tells us what the wrong baseline costs. If $b^*(x)$ is the best slope for task $x$, using $b(x)$ instead adds

$$
\begin{aligned}
&\bigl( b(x) - b^*(x) \bigr)^2 \\
&\quad \cdot \E\bigl[ \| \nabla \log p_\theta(Y \mid X) \|^2 \mid X = x \bigr]
\end{aligned}
$$

to the variance given $X = x$. This is the [penalty for the wrong slope](/blog/control-variates-are-just-linear-regression/#the-geometry), summed over the coordinates of the gradient. The best slope is
$b^*(x) = \frac{\E\left[ r(X, Y) \, \| \nabla \log p_\theta(Y \mid X) \|^2 \mid X = x \right]}{\E\left[ \| \nabla \log p_\theta(Y \mid X) \|^2 \mid X = x \right]}$, a weighted average of the reward. It's usually close to $v(x)$, but not equal to it.

</details>

<div id="cv-rl"></div>
<script defer src="/blog/js/play-bar.js"></script>
<script defer src="/blog/js/control-variates-rl.js"></script>

In the figure, there are four kinds of tasks, and critters for the model's attempts. Each task has 16 possible answers, 4 of which are right, except for the
impossible one, which has no right answers. The red bars show how noisy each task makes the gradient (the
exact variance given $X = x$, summed over the coordinates), and they're wider for tasks that are more common.

Press play to train the model, and change the mix to make the tasks easier or harder. If the tasks were all alike, one baseline would do. It's the *mix* that breaks it: the more
the pass rates differ, the more luck there is in the draw.

<details class="derivation" markdown="1">
<summary>The numbers</summary>

Here's the noise when all four kinds are
equally common, at the start and near the end of training:

<div style="overflow-x:auto" markdown="1">

| | Easy | Med. | Hard | Imp. | Avg. |
|---|---:|---:|---:|---:|---:|
| **Skill 0** passes | 95% | 50% | 8% | 0% | 38% |
| none | 0.71 | 0.40 | 0.08 | 0 | 0.30 |
| shared | 0.28 | 0.21 | 0.15 | 0.14 | 0.20 |
| per task | 0.05 | 0.21 | 0.07 | 0 | 0.08 |
| **Skill 5** passes | 100% | 99% | 92% | 0% | 73% |
| none | 0.75 | 0.74 | 0.69 | 0 | 0.55 |
| shared | 0.06 | 0.06 | 0.10 | 0.50 | 0.18 |
| per task | 0.0004 | 0.008 | 0.08 | 0 | 0.02 |

</div>

</details>

**Look at the impossible task.** There's nothing to learn from it: every attempt fails, so its true gradient is zero.
Without a baseline, that's exactly what it contributes. But a shared baseline says that every failure is
*worse than expected*, so the model runs away from whatever it just tried. The next time, it
runs away from something else. It averages out to zero, but it's pure noise. The better the model gets at everything else,
the higher the shared baseline, and the worse this gets. By the end, the impossible task causes 70% of the noise.

With its own baseline, we expected to fail, and we failed. No surprise, no update. The same goes for tasks that the
model has mastered. **What's left is the tasks in between, where the outcome is still in doubt.**

### Where do baselines come from?

We need to know what to expect, $v(x)$, before we can grade against it. The usual answer is to make a few attempts at the same task, and grade each one against the average of the others. This is what RLOO does ([Ahmadian et al., 2024](https://arxiv.org/abs/2402.14740)), and GRPO
([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) is a close relative. But with only a few attempts, that average is itself a matter of luck, and it can't tell a task that's impossible from one that the model can't solve *yet*. Other tasks can help with both.

<details class="derivation" markdown="1">
<summary>The details, and more places to look</summary>

**From other attempts.** Draw one task, $X$, and make $M$ attempts at it, $Y^{(1)}, \ldots, Y^{(M)} \simiid p_\theta(\cdot \mid X)$. Grade each attempt against the average of the others:

$$
B^{(m)} \defeq \frac{1}{M-1} \sum_{m' \neq m} r(X, Y^{(m')})
$$

Given the task, $B^{(m)}$ is an unbiased estimate of $v(X)$, and it's independent of $Y^{(m)}$, the attempt being graded, so the gradient stays unbiased. This leave-one-out
baseline is used by RLOO ([Ahmadian et al., 2024](https://arxiv.org/abs/2402.14740)), and GRPO
([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) uses a close relative. GRPO subtracts the average of all $M$ rewards, including the one being graded, which just shrinks the update by a factor of $1 - \frac{1}{M}$. It also divides by the standard deviation of the rewards, which isn't a control variate: it changes how much each task counts. In our example, with skill 0 and $M = 4$, the average noise is $0.11$, compared to $0.08$ if we knew
$v(X)$ and $0.20$ with a shared baseline.

**From the difficulty of the task.** Suppose each task has a difficulty score, $d(x)$, such as
how often some other model solves it. Regress $r(X, Y)$ on $d(X)$, across all of the tasks, and use the prediction as the baseline.
It's regression again, and you can blend the two. [Zeng et al. (2025)](https://arxiv.org/abs/2511.03710) do this in a simple form: they shrink each
task's average toward the average of the other tasks.

These are two notions of difficulty. The first, $v(x)$, is *relative*: how hard is this task for this
model, right now? It changes as the model learns. The second, $d(x)$, is closer to *absolute*: how hard is this task, period?
Only the second one can tell apart a task that's impossible from one that the model can't solve *yet*. They look the same to the
model, because it fails every time.

**From groups of tasks.** The score has mean zero for *every* task, so any function of the task is a valid baseline, and we don't need to know how big the groups are.
Group the tasks by how often you expect the model to pass, and grade each attempt against the average reward of the *other* tasks in its group. This is in between one
baseline for all and one per task, and it works even if you only make one attempt at each task.

**From the model itself.** Use the [probe](#how-to-see-more-of-your-luck) as the baseline. This is a value function, but it's a tiny one, because the language model does most of the work.
You can also let it watch the attempt unfold: when grading token $t$, the baseline can depend on everything before token $t$, but nothing after. If it peeks, then it's no longer independent
of the choice that it's grading. [POISE](https://arxiv.org/abs/2605.07579) peeks at whole attempts, and has a neat way out: it makes two attempts at each task, and uses the
features of one to grade the other.

</details>

### Keep the batches stable

Luck of the draw also muddies the training curve. The pass rate on a batch goes up when the model improves, but
also when the batch happens to be easy. In our example, at the start of training, the draw accounts for 61% of the variance. We'd like every batch to look like every other batch, so that
what changes from one step to the next is mostly the model.

So correct for the difficulty of the batch that you got, or build every batch with the same mix.[ref]How much does it help? I simulated a pool of 4,000 tasks, a quarter of them impossible, and
used the pass rate of a different model as the difficulty score. With batches of 64 tasks, correcting for it cut the variance by a factor of 2.2.[/ref]

For the gradient, you may want both. A baseline makes each task's gradient less noisy, but different tasks still pull the model in different directions, and a baseline can't do anything about which ones are in the batch:

$$
\begin{aligned}
\Var[\text{gradient}]
&= \underbrace{\E\bigl[ \Var[\text{gradient} \mid X] \bigr]}_{\text{a baseline helps}} \\
&+ \underbrace{\Var\bigl[ \E[\text{gradient} \mid X] \bigr]}_{\text{a stable mix helps}}
\end{aligned}
$$

## Luck in the training data

A lot of the work in pretraining goes into deciding which data is worth training on. That's a question about luck, too. Some of the web is like the impossible task: hard to predict, with nothing
to learn from it.

You can't tell by looking at the loss. Suppose the next token, $Y$, really comes from $p^*(\cdot \mid x)$. The expected loss has two parts:

$$
\begin{aligned}
&\E[-\log p_\theta(Y \mid X) \mid X = x] \\
&= \underbrace{\mathrm{H}(p^*(\cdot \mid x))}_{\text{luck}} + \underbrace{\KL(p^*(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x))}_{\text{left to learn}}
\end{aligned}
$$

A list of random digits has a high loss forever. Once the model knows that they're random, it's all luck: the expected gradient is zero, but the gradient of each sample isn't.

So, compare the loss to what you *expected* on this text. Use a second model, $p_{\text{ref}}$, that has already learned what it can from similar text:

$$
-\log p_\theta(Y \mid x) - \bigl( -\log p_{\text{ref}}(Y \mid x) \bigr)
$$

If $p_{\text{ref}}$ is good, the luck cancels, and what's left on average is what $p_\theta$ still has to learn. This is the idea behind RHO-LOSS ([Mindermann et al., 2022](https://arxiv.org/abs/2206.07137)), which looks
for points that are "learnable, worth learning, and not yet learnt". Rho-1 ([Lin et al., 2024](https://arxiv.org/abs/2404.07965)) also uses a reference model, to score one token at a time. Others predict
quality directly from the text. FineWeb-Edu ([Penedo et al., 2024](https://arxiv.org/abs/2406.17557)) uses a linear regression on a document's embedding, just like our [probe](#how-to-see-more-of-your-luck).

**Topics and quality.** The [Marin project](https://marin.community/blog/2026/09/11/marin-data-pipeline-overview/) has a nice explanation of how they do this in the open. They embed every document, cluster the embeddings into 40 topics, and give each
document one of five grades for quality. That makes 200 groups. Then, they don't guess which groups are good. They train hundreds of small models on different mixtures of the groups,
and fit a regression that predicts how well a model does from its mixture. Filtering is the special case where a group gets a weight of zero.

So it's groups and regression again, but this time, they *want* the slopes. That's when you have to worry about [interpreting them](/blog/control-variates-are-just-linear-regression/#dont-interpret-the-slope), and they do: they point out that a group's correlation
with performance isn't its isolated effect, because the weights sum to one. If you use more of one group, you use less of the others.

**This finds the luck, but it doesn't correct for it.** The reference model doesn't depend on $\theta$, so subtracting its loss doesn't change the gradient at all. It only helps you choose the data. So do the groups. And choosing the data
changes the question: you're now learning from a different distribution. A baseline reduces the noise and leaves the target alone. A filter moves the target, so you'd better like where it's going.
The impossible tasks are the exception. Their expected gradient is zero, so if you're sure that a task is impossible, you can throw it out and lose nothing.

## Summary

- Ask where the luck comes from. To see it, compare your sample to something that you know.
- A lucky draw is one that looks like it came from the successes.
- You can wait it out, share it, prevent it, average over it, or correct for it.
- You can be wrong about how much to correct, but not about what's normal.
- Decide what to do about luck before you see the result.
- Make sure that the luck you take out isn't the part you're learning from.
