title: Reversing a Sequence with Sublinear Space
date: 2016-10-01
comments: true
tags: algorithms, automatic-differentiation, datastructures

Suppose we have a computation which generates a sequence of states $s_1 \ldots
s_n$ according to $s_{t} = f(s_{t-1})$ where $s_0$ is given.

We'd like to devise an algorithm which can reconstruct each point in the
sequence efficiently as we traverse it backwards. You can think of this as
"hitting undo" from the end of the sequence or reversing a singly linked list.

Obviously, we *could* just record the entire sequence, but if $n$ is large *or*
the size of each state is large, this will be infeasible.

In the animation below, each critter is a state held in memory. It can hop right (apply $f$) and leave a copy where it stood, but it can't go back. The tiles have to be read off from right to left.

<div class="undo-fig" data-idea="all"></div>

In the diagram under the tiles, time runs down: blue lines are critters waiting, red lines are hops, and yellow dots are states being read off. The number of lines at any height is the memory in use.

## Idea 0: Rerun

Rerun the forward pass $n$ times. Runtime $\mathcal{O}(n^2)$, space
  $\mathcal{O}(1)$.

<div class="undo-fig" data-idea="0"></div>

## Idea 1: Checkpoints

Suppose we save $0 < k \le n$ evenly spaced "checkpoint" states.
Clearly, this gives us $\mathcal{O}(k)$ space, but what does it do to the
runtime?  Well, if we are at time $t$ then we have to "replay" computation from
the last recorded checkpoint to get $s_t$, which takes $\mathcal{O}(n/k)$ time. Thus, the
overall runtime becomes $\mathcal{O}(n^2/k)$. This runtime is not ideal.

<div class="undo-fig" data-idea="1"></div>

## Idea 2: Checkpoints + chunk

*Idea 1* did something kind of silly: within a chunk of size $n/k$,
it does each computation multiple times! Suppose we increase the memory
requirement *just a little bit* to remember the current chunk we're working on,
making it now $\mathcal{O}(k + n/k)$. Now, we compute each state at most $2$
times: once in the initial sequence and once in the reverse. This implies a
*linear* runtime.

Now, the question: how should we set $k$ so that we minimize
extra space? Easy! Solve the following little optimization problem:

$$
\underset{k}{\textrm{argmin}}\ k+n/k = \sqrt{n}
$$

<details class="derivation" markdown="1">
<summary>Derivation</summary>

To get the minimum, we solve for $k$ that sets the derivative to zero.
$$
\begin{eqnarray}
    0 &=& \frac{\partial}{\partial k} \left[ k+n/k \right] \\
      &=& 1-n/k^2 \\
n/k^2 &=& 1 \\
  k^2 &=& n \\
    k &=& \sqrt{n}
\end{eqnarray}
$$
Since it's safe to assume that $n,k \ge 1$ and $\frac{\partial^2}{\partial k\,
\partial k} = 2 n / k^3 > 0$ this is indeed a minimum. It's also the global minimum
because $k+n/k$ is convex in $k$ when $n,k > 0$.

</details>

That's nuts! We get away with *sublinear* space $\mathcal{O}(\sqrt{n})$ and we
only blow up our runtime by a factor of 2. Also, I really love the "introduce a
parameter then optimize it out" trick.

<div class="undo-fig" data-idea="2"></div>

<details class="derivation" markdown="1">
<summary>Code</summary>

```python
def sqrt_space(f, s0, n):
    k = int(ceil(sqrt(n)))
    memory = {}
    s = s0
    t = 0
    while t <= n:
        if t % k == 0:
            memory[t] = s
        s = f(s)
        t += 1
    b = n
    while b >= k:
        # last chunk may be shorter than k.
        c = ((n % k) or k) if b == n else k
        for s in reversed(step(f, memory[b-c], c)):
            yield s
            b -= 1

def step(f, s, k):
    "Take `k` steps from state `s`, save path. Cost: O(k) space, O(k) time."
    if k == 0:
        return []
    B = [s]
    for _ in range(k-1):
        s = f(s)
        B.append(s)
    return B
```

</details>

## Idea 3: Recursion

What if we apply "the remember $k$ states" trick *recursively*? I'm
going to work this out for $k=2$ (and then claim that the value of $k$ doesn't
matter).

To reverse a chunk $[b,e)$ of size $n = e - b$, run forward to get the midpoint
at $s_{m}$, where $m=b + \lfloor n/2 \rfloor$. Next, recurse on the left and right chunks $[b,m)$ and $[m,e)$.
We hit the base case when the width of the interval is
one.

<div class="undo-fig" data-idea="3"></div>

Note that we implicitly store midpoints as we recurse (thanks to the stack
frame).  The max depth of the recursion is $\mathcal{O}(\log n)$, which gives us
a $\mathcal{O}(\log n)$ space bound.

We can characterize runtime with the following recurrence relation, $T(n) = 2
\cdot T(n/2) + \mathcal{O}(n)$. Since we recognize this as the recurrence for
mergesort, we know that it flattens to $\mathcal{O}(n \log n)$ time. Also, just
like in the case of sorting, the branching factor doesn't matter so we're happy
with our initial assumption that $k=2$.

<details class="derivation" markdown="1">
<summary>Code</summary>

```python
def recursive(f, s0, b, e):
    if e - b == 1:
        yield s0
    else:
        # do O(n/2) work to find the midpoint with O(1) space.
        s = s0
        d = (e-b)//2
        for _ in range(d):
            s = f(s)
        for s in recursive(f, s, b+d, e):
            yield s
        for s in recursive(f, s0, b, b+d):
            yield s
```

</details>

## Summary

Here is what each idea costs with $k = \sqrt{n}$. The numbers are counts from the animations: hops are applications of $f$, and critters are states in memory.

<div id="undo-summary">
<table>
<thead><tr><th></th><th>Time (hops)</th><th>Space (critters)</th></tr></thead>
<tbody>
<tr data-i="all"><td>Record everything</td><td><b></b> $\mathcal{O}(n)$</td><td><b></b> $\mathcal{O}(n)$</td></tr>
<tr data-i="0"><td>Idea 0: rerun</td><td><b></b> $\mathcal{O}(n^2)$</td><td><b></b> $\mathcal{O}(1)$</td></tr>
<tr data-i="1"><td>Idea 1: checkpoints</td><td><b></b> $\mathcal{O}(n \sqrt{n})$</td><td><b></b> $\mathcal{O}(\sqrt{n})$</td></tr>
<tr data-i="2"><td>Idea 2: checkpoints + chunk</td><td><b></b> $\mathcal{O}(n)$</td><td><b></b> $\mathcal{O}(\sqrt{n})$</td></tr>
<tr data-i="3"><td>Idea 3: recursion</td><td><b></b> $\mathcal{O}(n \log n)$</td><td><b></b> $\mathcal{O}(\log n)$</td></tr>
</tbody>
</table>
</div>
<script defer src="/blog/js/undo.js"></script>

## Remarks

The algorithms described in this post are generic algorithmic tricks, which have
been used in a number of places, including

* The classic computer science interview problem of reversing a singly linked list
  under a tight budget on *additional* memory.

* Backpropagation for computing gradients in sequence models, including HMMs ([Zweig & Padmanabhan, 2000](https://www.microsoft.com/en-us/research/wp-content/uploads/2000/01/icslp00_logspace.pdf))
  and RNNs ([Chen et al., 2016](https://arxiv.org/abs/1604.06174v2)). I have
  sample code below that illustrates the basic idea.

* Memory-efficient [omniscient debugging](https://arxiv.org/pdf/cs/0310016v1),
  which allows a user to inspect program state while moving forward *and
  backward* in time.

## Sample Code

* [The basics](https://gist.github.com/timvieira/d2ac72ec3af7972d2471035011cbf1e2):
  Simple implementation complete with test cases.

* [Memory-efficient backprop in an RNN](https://gist.github.com/timvieira/aceb64047aed1b13bf4e4da3b9a4c0ea):
  A simple application with test cases, of course.
