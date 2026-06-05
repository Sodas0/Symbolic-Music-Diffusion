# Derivation: $H_{\text{uniform}}(X_0 \mid X_t)$ for the uniform-replacement kernel

Step-by-step derivation of the exact per-position posterior entropy
$H(X_0 \mid X_t)$ used as the uniform-kernel reference H-curve in this project.
Here $X_0$ is the **clean** token — the $t=0$ state of the forward diffusion
process — which the implementation calls `Y` / `p_Y`.

- **Implements:** `H_uniform_exact(t, p_Y, H_Y)` in
  `data/compute_uniform_entropy_priors.py` (the values stored in
  `H_uniform_table` inside `data/uniform_entropy_priors.npz`). The code's
  `p_Y` / `H_Y` are the prior over $X_0$ and its entropy, i.e. $\pi = p_{X_0}$
  and $H(X_0)$.
- **Used by:** the D3PM H-matching (`_solve_d3pm_timestep`, `match="uniform"`)
  and the D2 dense-Gaussian H-matching, as the target curve they invert against.
- **Verified:** matches the implementation *and* a brute-force joint-distribution
  computation to machine precision (< $10^{-9}$ nats) for $N \in \{4, 17, 128\}$
  across $t \in [0,1]$; endpoints $H(X_0\mid X_t)\to 0$ as $t\to0$ and
  $H(X_0\mid X_t)\to H(X_0)$ as $t\to1$ hold.

---

## Result
(Bayes' rule)
$$
\boxed{\;H(X_0 \mid X_t) \;=\; H(X_t \mid X_0)\; \;-\; H(X_t) \;+\; H(X_0)}
$$

with, for a single category of $N$ token states under empirical prior $\pi$,

$$
\begin{aligned}
H(X_0) \;&=\; -\sum_{i=0}^{N-1} \pi_i \ln \pi_i, \\[4pt]
H(X_t) \;&=\; -\sum_{j=0}^{N-1}\Big[(1-t)\pi_j + \tfrac{t}{N}\Big]
                \,\ln\!\Big[(1-t)\pi_j + \tfrac{t}{N}\Big], \\[4pt]
H(X_t \mid X_0) \;&=\; -\Big(1 - t + \tfrac{t}{N}\Big)\ln\!\Big(1 - t + \tfrac{t}{N}\Big)
                     \;-\; (N-1)\,\tfrac{t}{N}\,\ln\!\tfrac{t}{N}.
\end{aligned}
$$

All entropies in **nats** (natural log); use the convention $0\ln 0 = 0$.

---

## 1. Setup and notation

Consider one attribute category (pitch, velocity, duration, or time-shift) in
isolation. It has $N$ ordinal token states indexed $\{0,1,\dots,N-1\}$.

- $X_0$ — the **clean** token at a position: the $t=0$ state of the forward
  process, distributed according to the empirical token-frequency prior
  $p_{X_0}(i) = \pi_i$ (measured from the training corpus; $\sum_i \pi_i = 1$).
  Its states are indexed by $i$.
- $X_t$ — the **corrupted** token after applying the forward kernel at
  corruption level $t \in [0,1]$. Its states are indexed by $j$.
- We want $H(X_0 \mid X_t)$: the residual uncertainty (equivocation) about the
  clean token *given* the corrupted observation. This is the information the
  corruption has **not** destroyed in posterior terms — equivalently
  $H(X_0) - I(X_0;X_t)$.

Corruption acts **independently per position**, so we may reason about a single
$(X_0, X_t)$ pair; the per-position quantity is the building block (see §6).

## 2. The forward kernel (uniform replacement)

The uniform-replacement kernel does the following independently at each position:

- with probability $1-t$: **keep** the token unchanged;
- with probability $t$: **replace** it by a draw from the uniform distribution
  over all $N$ states (the redraw *includes* the original token).

Hence the channel (conditional law of the corrupted token given the clean one):

$$
q(X_t = j \mid X_0 = i) \;=\; (1-t)\,\mathbb{1}[i = j] \;+\; t\cdot\frac{1}{N}.
$$

This takes exactly two distinct values:

$$
q(X_t = j \mid X_0 = i) =
\begin{cases}
\; p_{\text{keep}} := \big(1-t\big) + \dfrac{t}{N}, & j = i \quad(\text{the original token}),\\[8pt]
\; q_{\text{rep}} := \dfrac{t}{N}, & j \neq i \quad(\text{any one other token}).
\end{cases}
$$

**Why $p_{\text{keep}} \neq 1-t$:** the token also stays equal to $i$ when a
replacement fires (prob $t$) but the uniform redraw happens to land back on $i$
(prob $1/N$), contributing the extra $t/N$. **Why $q_{\text{rep}} \neq t$:** the
replacement mass $t$ is spread uniformly over all $N$ draws, so any *specific*
other token receives only $t/N$.

**Normalization check** (one diagonal mass + $N-1$ off-diagonal masses):

$$
p_{\text{keep}} + (N-1)\,q_{\text{rep}}
= (1-t) + \frac{t}{N} + (N-1)\frac{t}{N}
= (1-t) + t = 1. \qquad\checkmark
$$

## 3. Strategy: use the entropy decomposition, not the posterior

Computing $H(X_0\mid X_t)$ *directly* requires the posterior
$p(i\mid j) = \pi_i\,q(j\mid i)/p_{X_t}(j)$ and a double sum; because
$q(j\mid i)$ is case-split on $i=j$, that posterior does **not** collapse to a
clean closed form. Instead we route through the mutual information, whose three
component entropies each have simple closed forms. This is exact, not an
approximation. (In fact, pushing the direct computation through algebraically
makes the $j$-dependent normalizers $p_{X_t}(j)$ cancel and reproduces the
identity below — so the identity is the *simplified form* of the direct route,
not a detour around it.)

## 4. Lemma: Bayes' rule for conditional entropy

For any two random variables, the joint entropy factors two ways via the chain
rule of entropy:

$$
H(X_0, X_t) = H(X_0) + H(X_t \mid X_0) = H(X_t) + H(X_0 \mid X_t).
$$

Equating the two right-hand sides and solving for the term we want gives **Bayes'
rule for conditional entropy** (see the *Conditional entropy* article):

$$
H(X_0 \mid X_t) = H(X_t \mid X_0) - H(X_t) + H(X_0).
\tag{$\star$}
$$

Equivalently, $I(X_0;X_t) = H(X_0) - H(X_0\mid X_t) = H(X_t) - H(X_t\mid X_0)$.
We now evaluate the three terms on the right of $(\star)$.

## 5. Evaluating the three terms

### 5.1 Prior entropy $H(X_0)$

This is just the entropy of the (given) empirical prior:

$$
H(X_0) = -\sum_{i=0}^{N-1} \pi_i \ln \pi_i.
$$

### 5.2 Corrupted marginal entropy $H(X_t)$

First marginalize the clean token out of the joint to get the law of $X_t$:

$$
\begin{aligned}
p_{X_t}(j)
&= \sum_{i} \pi_i \, q(X_t = j \mid X_0 = i)
 = \sum_{i} \pi_i \Big[(1-t)\,\mathbb{1}[i=j] + \tfrac{t}{N}\Big] \\
&= (1-t)\,\pi_j + \frac{t}{N}\underbrace{\sum_{i}\pi_i}_{=\,1}
 = (1-t)\,\pi_j + \frac{t}{N}.
\end{aligned}
$$

So the corrupted marginal is a **mixture**: a fraction $(1-t)$ of the original
prior $\pi$ plus a fraction $t$ of the uniform distribution $U=1/N$, i.e.
$p_{X_t} = (1-t)\,\pi + t\,U$. Its entropy:

$$
H(X_t) = -\sum_{j=0}^{N-1}\Big[(1-t)\pi_j + \tfrac{t}{N}\Big]
           \,\ln\!\Big[(1-t)\pi_j + \tfrac{t}{N}\Big].
$$

### 5.3 Channel (conditional) entropy $H(X_t \mid X_0)$

By definition $H(X_t \mid X_0) = \sum_i \pi_i\, H(X_t \mid X_0 = i)$. Fix a clean
token $i$. From §2 the conditional law $q(\cdot\mid i)$ is *one* mass
$p_{\text{keep}}$ (on $j=i$) and $N-1$ equal masses $q_{\text{rep}}$ (on the
other tokens), so

$$
H(X_t \mid X_0=i)
= -\,p_{\text{keep}}\ln p_{\text{keep}}
  - (N-1)\,q_{\text{rep}}\ln q_{\text{rep}}.
$$

**Key observation:** this value does **not** depend on $i$ — every clean token
sees an output distribution of the same shape (a spike on itself plus a uniform
floor elsewhere). Therefore the prior averages out trivially:

$$
H(X_t \mid X_0) = \sum_i \pi_i\, H(X_t\mid X_0=i)
= H(X_t \mid X_0=i)\underbrace{\sum_i \pi_i}_{=\,1}
= -\,p_{\text{keep}}\ln p_{\text{keep}} - (N-1)\,q_{\text{rep}}\ln q_{\text{rep}}.
$$

Substituting $p_{\text{keep}} = 1 - t + \tfrac{t}{N}$ and
$q_{\text{rep}} = \tfrac{t}{N}$:

$$
H(X_t \mid X_0) = -\Big(1 - t + \tfrac{t}{N}\Big)\ln\!\Big(1 - t + \tfrac{t}{N}\Big)
                - (N-1)\,\tfrac{t}{N}\,\ln\!\tfrac{t}{N}.
$$

(The empirical prior $\pi$ enters $(\star)$ only through $H(X_0)$ and $H(X_t)$;
the channel term is prior-independent.)

## 6. Assembled formula

Plugging §5.1–§5.3 into $(\star)$ gives the boxed result at the top. Fully
substituted in one line:

$$
H(X_0 \mid X_t)
= -\sum_{i} \pi_i \ln \pi_i
\;+\; \sum_{j}\!\Big[(1-t)\pi_j + \tfrac{t}{N}\Big]\ln\!\Big[(1-t)\pi_j + \tfrac{t}{N}\Big]
\;-\; p_{\text{keep}}\ln p_{\text{keep}} - (N-1)\,q_{\text{rep}}\,\ln q_{\text{rep}}.
$$

**Per category / per position.** Each of the 4 categories has its own $N$ and
its own prior $\pi$, so this curve is computed independently per category (the
stored table has shape `(n_grid, 4)`). Because forward corruption factorizes
over positions, the sequence-level conditional entropy is just the sum of these
per-position values over all positions in the sequence; the per-position
quantity above is the exact building block.

## 7. Endpoint sanity checks

**No corruption, $t=0$:** the channel is the identity, so $X_t = X_0$. Then
$p_{\text{keep}}=1$, $q_{\text{rep}}=0$, and $p_{X_t}(j)=\pi_j$, giving

$$
H(X_t)\big|_{t=0} = H(X_0), \qquad
H(X_t\mid X_0)\big|_{t=0} = -1\cdot\ln 1 - (N-1)\cdot 0 = 0,
$$
$$
\Rightarrow\quad H(X_0\mid X_t)\big|_{t=0} = 0 - H(X_0) + H(X_0) = 0. \qquad\checkmark
$$

Observing an uncorrupted token pins down $X_0$ exactly — zero residual
uncertainty.

**Full corruption, $t=1$:** $p_{\text{keep}}=q_{\text{rep}}=\tfrac{1}{N}$, so the
channel output is uniform and $p_{X_t}(j)=\tfrac{1}{N}$, giving

$$
H(X_t)\big|_{t=1} = \ln N, \qquad
H(X_t\mid X_0)\big|_{t=1} = -N\cdot\tfrac{1}{N}\ln\tfrac{1}{N} = \ln N,
$$
$$
\Rightarrow\quad H(X_0\mid X_t)\big|_{t=1} = \ln N - \ln N + H(X_0) = H(X_0). \qquad\checkmark
$$

The corrupted token is independent of $X_0$, so the posterior equals the prior
and the equivocation is the full prior entropy. Equivalently
$I(X_0;X_t)$ runs from $H(X_0)$ at $t=0$ down to $0$ at $t=1$.

## 8. Conventions and notes

- **Units.** Natural log → nats. For bits, replace every $\ln$ with $\log_2$.
- **Numerical floor.** The code adds $10^{-12}$ inside each log to avoid
  $\ln 0$; this implements the $0\ln 0 = 0$ convention and is not part of the
  mathematics.
- **Why this is the *exact* curve.** The only empirical input is the prior
  $\pi$ (measured token frequencies); every other quantity is closed form. There
  is no Monte-Carlo sampling of corrupted data, hence no estimator bias — unlike
  the sampled MI curves in `MutualInformation/emperical_entropy.py`, which
  estimate the analogous quantity empirically and serve as a cross-check.
- **Relation to masking.** The masking reference curve is the simpler
  $H_{\text{mask}}(X_0\mid X_t) = t\,H(X_0)$. (Masking uses a *distinguishable*
  absorbing symbol: an un-masked token reveals $X_0$ exactly, a masked one
  reveals nothing, so $H(X_0\mid X_t) = (1-t)\cdot 0 + t\cdot H(X_0) = t\,H(X_0)$.)
  The uniform curve lies **above** it for $t\in(0,1)$, with equality only at the
  endpoints $t\in\{0,1\}$: uniform replacement is *indistinguishable* from
  "kept," so the receiver can never be certain which tokens are original, and
  that added ambiguity raises the equivocation relative to masking. (E.g. $N=4$,
  $t=0.5$: $H_{\text{uniform}} = 0.648$ vs $H_{\text{mask}} = 0.417$ nats.) See
  `entropy-comparison-methodology.md`.
