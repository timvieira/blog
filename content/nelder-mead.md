title: Black-Box Optimization
date: 2018-03-16
comments: true
tags: optimization, calculus

Black-box optimization algorithms are a fantastic tool that everyone should be
aware of. I frequently use black-box optimization algorithms for prototyping and
when gradient-based algorithms fail,
e.g., because the function is not differentiable,
because the function is truly opaque (no gradients),
because the gradient would require too much memory to compute efficiently.

From a young age, we are taught to love gradients and never learn about any
optimization algorithms other than gradient descent. I believe this obsession
has put us in a local optimum. I've been amazed at how few people know about
non-gradient algorithms for optimization. Although, this is slowly improving
thanks to the prevalence of hyperparameter optimization, so most people have
used random search and at least know of Bayesian optimization.

There are many ways to optimize a function! The gradient just happens to have a
[beautiful](/blog/backprop-is-not-just-the-chain-rule/) and
[computationally efficient](/blog/evaluating-fx-is-as-fast-as-fx/)
shortcut for finding *the direction of steepest descent* in Euclidean space.

**What is a descent direction anyway?** For minimizing a function $f:
\mathbb{R}^d \mapsto \mathbb{R}$, a descent direction for $f$ at
a point $x$ is a vector in $\mathbb{R}^d$ along which $f$ initially decreases. The
gradient gives us one via the unique $d$-dimensional hyperplane in
$\mathbb{R}^{d+1}$ that is tangent to the surface of $f$ at $x$; the $(d+1)^{\text{th}}$
coordinate comes from the value $f(x)$&mdash;think of it like a first-order
Taylor approximation to $f$ at $x$. (For an in-depth discussion on notions of
*steepest* descent, check out
[this post](https://timvieira.github.io/blog/steepest-ascent/).)

**The baseline:** Without access to gradient code, *approximating* the gradient
takes $d+1$ function evaluations via the finite-difference approximation to the
gradient,[ref]Of course, it's better to use the two-sided difference
approximation to the gradient in practice, which requires $2 \cdot d$ function
evaluations, not $d+1$.
[/ref] which I've discussed a
[few](http://timvieira.github.io/blog/gradient-vector-product/)
[times](http://timvieira.github.io/blog/how-to-test-gradient-implementations/). This
shouldn't be surprising since that's the size of the object we're looking for
anyways![ref]Note that we can get noisy approximations with many fewer
than $\mathcal{O}(d)$ evaluations, e.g.,
[SPSA](https://en.wikipedia.org/wiki/Simultaneous_perturbation_stochastic_approximation)
or even REINFORCE obtain gradients approximations with just $\mathcal{O}(1)$
evaluations per iteration.[/ref]

**Can we do better?** Suppose we had <span data-nm="drop">$(d+1)$ arbitrary points</span>
$\boldsymbol{x}^{(1)}, \ldots, \boldsymbol{x}^{(d+1)}$ in $\mathbb{R}^d$ with
values $f^{(i)} = f(\boldsymbol{x}^{(i)}).$ Can we efficiently find a
descent direction without extra $f$ evaluations?

**The Nelder-Mead trick:** Take <span data-nm="worst">the worst-performing point in this set
$\boldsymbol{x}^{(\text{worst})}$</span> and consider moving that point through the
<span data-nm="center">center-of-mass of the $d$ remaining points</span>. Call this <span data-nm="direction">the NM direction</span>. At <span data-nm="search">some
point along that direction (think line search)</span> there will be <span data-nm="flip">a good place to put
that point</span>, which will often make it the new best point. We can now repeat this
process: pick the worst point, reflect it through the center of mass, etc.

<figure id="nelder-mead">
<img src="/blog/images/Nelder-Mead_Himmelblau.gif" alt="Nelder-Mead animation"><br><em>(animation source: Wikipedia page for Nelder-Mead)</em>
<script defer src="/blog/js/nelder-mead.js"></script>
</figure>


 - The cost of finding the NM descent direction requires no additional function
   evaluations, which allows the method to be very frugal with function
   evaluations. Of course, stepping in the search direction should use line
   search, which will require additional function evaluations; gradient-based
   methods also benefit from line search.

 - Finding the worst point can be done in time $\mathcal{O}(\log d)$ using a
   [heap](https://en.wikipedia.org/wiki/Heap_(data_structure)).

 - This NM direction is not the steepest descent direction&mdash;like the
   gradient&mdash;but it often gives a reasonable descent direction to
   follow. There are no guarantees, though: NM can converge to a nonstationary
   point, even when $f$ is strictly convex
   ([McKinnon, 1998](https://doi.org/10.1137/S1052623496303482)). Often, the NM direction is more useful than the gradient direction
   because it is not based on an infinitesimal ball around the current point
   like the gradient. NM often "works" on noisy and nonsmooth functions where
   gradients do not exist.

 - On high-dimensional problems, NM requires a significant number of "warm up"
 *function* evaluations before it can take its first informed step. Whereas,
 gradient descent could plausibly CONVERGE in fewer *gradient* evaluations
 (assuming sufficiently "nice" functions)! So, if you have a
 high-dimensional problem and efficient gradients, use them.

 - For $d = 2$, we can visualize this as a triangle with corners that
   "stick" to the surface of the function. At each iteration, the highest
   (i.e., worst performing) point is the one most likely to be affected by
   "gravity" which causes it to flip through the middle of the triangle, as the
   other points stay stuck.

 - This is exactly the descent direction used in the
   [Nelder-Mead algorithm](https://en.wikipedia.org/wiki/Nelder%E2%80%93Mead_method)
   (Nelder & Mead, 1965), which happens to be a great default algorithm for
   locally optimizing functions without access to gradients. Matlab and scipy
   users may know it better as
   [``fmin``](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.fmin.html).
   There are some additional "search moves" required to turn NM into a robust
   algorithm; these include shrinking and growing the set of points. I won't try
   to make yet another tutorial on the specifics of Nelder-Mead, as several
   already exist, but rather bring it to your attention as a plausible approach
   for efficiently finding descent directions. You can find a tutorial with
   plenty of visualization on its
   [Wikipedia page](https://en.wikipedia.org/wiki/Nelder%E2%80%93Mead_method).

### Summary

I described the Nelder-Mead search direction as an efficient way to leverage
past function evaluations to find a descent direction, which serves as a
reasonable alternative to gradients when they are unavailable (or not useful).


### Further Reading

 - There are plenty of other black-box optimization algorithms out there. The
   wiki page on
   [derivative-free optimization](https://en.wikipedia.org/wiki/Derivative-free_optimization)
   is a good starting point for learning more.


### Footnotes

