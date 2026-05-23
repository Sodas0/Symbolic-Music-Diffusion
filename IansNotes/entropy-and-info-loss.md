# Derivations

## Entropy under masking

### Per-position derivation

We work at a single position $i$, with $Y_i$ the clean token and $X_{t,i}$ the corrupted token at that position. The forward (masking) kernel is
$$
q(X_{t,i} \mid Y_i) = \begin{cases}
t & \text{if } X_{t,i} = \texttt{[MASK]} \\
1 - t & \text{if } X_{t,i} = Y_i \\
0 & \text{otherwise}
\end{cases}
$$
i.e., with probability $t$ replace the token at position $i$ with `[MASK]`, otherwise keep it.

**Step 1: marginal of $X_{t,i}$.**
$$
p(X_{t,i} = \texttt{[MASK]}) = t, \qquad p(X_{t,i} = v) = (1 - t) \cdot p(Y_i = v) \text{ for } v \neq \texttt{[MASK]}.
$$

**Step 2: posterior $p(Y_i \mid X_{t,i})$.** Bayes' rule gives:
- $X_{t,i} = \texttt{[MASK]}$ carries no information about $Y_i$, so $p(Y_i \mid X_{t,i} = \texttt{[MASK]}) = p(Y_i)$ (the data prior at position $i$).
- $X_{t,i} = v$ for $v \neq \texttt{[MASK]}$ means position $i$ was *not* masked, so $Y_i = v$ exactly:
  $$
  p(Y_i \mid X_{t,i} = v) = \begin{cases}
  1 & \text{if } Y_i = v \\
  0 & \text{otherwise.}
  \end{cases}
  $$

**Step 3: posterior entropy at each observed $X_{t,i}$.**
$H(Y_i \mid X_{t,i} = v) = 0$ for $v \neq \texttt{[MASK]}$ (deterministic posterior). 
Derivation:
  $$
  H(Y_i \mid X_{t,i} = v) = -\sum_{y_i} p(y_i \mid X_{t,i} = v) \cdot \log p(y_i \mid X_{t,i} = v).
  $$
  From the posterior in step 2, $p(y_i \mid X_{t,i} = v) = 1$ if $y_i = v$ and $0$ otherwise, so split the sum into those two cases:
  $$
  = \underbrace{-1 \cdot \log(1)}_{y_i = v \text{ term}} + \underbrace{-\sum_{y_i \neq v} 0 \cdot \log(0)}_{y_i \neq v \text{ terms}} = 0 + 0 = 0.
  $$
  The $y_i = v$ term is exactly $0$ since $\log(1) = 0$. The $y_i \neq v$ terms hit the $0 \cdot \log(0)$ form, which is technically indeterminate ($\log(0) = -\infty$) but resolved by the standard information-theory convention $0 \cdot \log(0) := 0$, justified by $\lim_{p \to 0^+} p \log p = 0$. So every term in the sum is $0$ and $H(Y_i \mid X_{t,i} = v) = 0$.

$H(Y_i \mid X_{t,i} = \texttt{[MASK]}) = H(Y_i)$ (full prior uncertainty remains).
Derivation:
$$  
H(Y_i \mid X_{t,i} = [MASK]) = -\sum_{y_i} p(y_i \mid X_{t,i} = [MASK]) \cdot \log p(y_i \mid X_{t,i} = [MASK]).
$$
Using posterior from step 2 we get:
$$
-\sum_{y_i} p(y_i) \cdot \log p(y_i) = H(Y_i)
$$

**Step 4: average over $X_{t,i}$.**
$$
H(Y_i \mid X_{t,i}) = \sum_{x_{t,i}} p(X_{t,i} = x_{t,i}) \cdot H(Y_i \mid X_{t,i} = x_{t,i})
$$
$$
= t \cdot H(Y_i) + \sum_{v \neq \texttt{[MASK]}} (1 - t) \cdot p(Y_i = v) \cdot 0 = t \cdot H(Y_i)
$$

So the per-position result is simply
$$
\boxed{H(Y_i \mid X_{t,i}) = t \cdot H(Y_i)}.
$$

We can upper bound this by assuming $H(Y_i)$ is uniform over the vocabulary of size $N$, giving us 
$$
H(Y_i) = \log(N) \rightarrow H(Y_i | X_{t, i}) = t \cdot \log(N)
$$
Which follows directly from the definition of entropy under a uniform data distribution.
In practice $H(Y_i) < log(N)$ for any distribution of $Y_i$ that is non-uniform, but the distribution of $Y_i$ is invariant across our comparisons so the uniformity upper bound is fine for our purposes.

### Sequence-level result (n positions, independent masks)

If positions are independent (both in the data prior and in the masking) and masking is applied i.i.d. per position with rate $t$:
$$
H(Y_{1:n} \mid X_{t, 1:n}) = \sum_{i=1}^n H(Y_i \mid X_{t,i}) = n \cdot t \cdot H(Y_i).
$$
Real data has cross-position correlations, so the sequence-level joint entropy $H(Y_{1:n})$ is smaller than $n \cdot H(Y_i)$. So this is an additional layer of upper-bounding to the uniform vocabulary assumption.

## Entropy under uniform corruption

### Per-position derivation

Again work at a single position $i$, with $Y_i$ the clean token and $X_{t,i}$ the corrupted token, both over a vocabulary of size $N$. The forward (uniform-replacement) kernel is
$$
q(X_{t,i} = v \mid Y_i = y) = \begin{cases}
(1 - t) + t/N & \text{if } v = y \\
t/N & \text{if } v \neq y
\end{cases}
$$
i.e., with probability $1 - t$ keep $Y_i$, with probability $t$ replace it with a uniformly-random token from the vocabulary. The $t/N$ in the $v = y$ row is the chance the random replacement happens to land on the original token.

**Step 1: marginal of $X_{t,i}$.**
$$
p(X_{t,i} = v) = \sum_y p(Y_i = y) \cdot q(X_{t,i} = v \mid Y_i = y)
$$
$$
= p(Y_i = v) \cdot [(1 - t) + t/N] + (1 - p(Y_i = v)) \cdot t/N
$$
$$
= (1 - t) \cdot p(Y_i = v) + t/N.
$$

**Step 2: posterior $p(Y_i \mid X_{t,i})$.** Bayes' rule gives:
$$
p(Y_i = y \mid X_{t,i} = v) = \frac{p(Y_i = y) \cdot q(X_{t,i} = v \mid Y_i = y)}{p(X_{t,i} = v)}.
$$

Under the uniform-prior assumption $p(Y_i = y) = 1/N$, the marginal $p(X_{t,i} = v) = 1/N$ is also uniform, and the posterior reduces to
$$
p(Y_i = y \mid X_{t,i} = v) = \begin{cases}
(1 - t) + t/N & \text{if } y = v \\
t/N & \text{if } y \neq v.
\end{cases}
$$
Notice this is identical to the kernel — a symmetry inherent to uniform corruption with a uniform prior. Unlike masking, *every* observation leaves residual uncertainty: even when we see $v$, there's a $t/N$-flavored chance per non-$v$ token that the original was something else.

**Step 3: posterior entropy at each observed $X_{t,i}$.** Under uniform prior the posterior shape is the same for every $v$: one outcome at probability $p \equiv (1 - t) + t/N$, and $N - 1$ outcomes each at probability $t/N$. Note $1 - p = t(N-1)/N$.
$$
H(Y_i \mid X_{t,i} = v) = -p \log p - (N - 1) \cdot \frac{t}{N} \log \frac{t}{N}.
$$
Group the $\log$ terms by factoring out the $(1 - p)$ total mass on the $y \neq v$ branch:
$$
= -p \log p - (1 - p) \log \frac{1 - p}{N - 1}
$$
$$
= -p \log p - (1 - p) \log(1 - p) + (1 - p) \log(N - 1)
$$
$$
= H_2(p) + (1 - p) \log(N - 1),
$$
where $H_2(p) = -p \log p - (1 - p) \log(1 - p)$ is the binary entropy function. Substituting $1 - p = t(N - 1)/N$:
$$
H(Y_i \mid X_{t,i} = v) = H_2\!\left(1 - \tfrac{t(N - 1)}{N}\right) + \tfrac{t(N - 1)}{N} \log(N - 1).
$$

For large $N$, $(N - 1)/N \to 1$ and $\log(N - 1) \to \log N$, giving the cleaner approximation
$$
H(Y_i \mid X_{t,i} = v) \approx H_2(t) + t \log N.
$$
(Using $H_2(p) = H_2(1 - p)$, so $H_2(1 - t(N-1)/N) \approx H_2(t)$.)

**Step 4: average over $X_{t,i}$.** Under uniform prior the posterior entropy is the same for every observed $v$, so the average equals each term:
$$
\boxed{H(Y_i \mid X_{t,i}) \approx H_2(t) + t \log N}
$$
(exact form: $H_2(1 - t(N-1)/N) + t(N-1)/N \cdot \log(N-1)$).

**Contrast with masking.** Mask gets $t \log N$; uniform gets an extra $H_2(t)$ on top. The $H_2(t)$ is the residual uncertainty about *whether* the observed token is the original or a random hit — masking has no such ambiguity since `[MASK]` is unambiguously a corruption marker. This is the gap the D2 uniform-match formula compensates for. See D3PM (Austin et al. 2021), Appendix A.7 for the original derivation.

**Non-uniform-prior generalization.** The two terms have different prior-dependencies. Introduce the latent $A = \mathbb{1}[\text{position was resampled}]$ and decompose:
$$
H(Y_i \mid X_{t,i}) = H(A \mid X_{t,i}) + H(Y_i \mid A, X_{t,i}) - H(A \mid Y_i, X_{t,i}).
$$
- $H(Y_i \mid A, X_{t,i}) = t \cdot H(Y_i)$ **exactly, for any prior**: given $A = 0$ the position is kept so $Y_i = X_{t,i}$ (contributes 0), and given $A = 1$ the position is independent of $X_{t,i}$ (contributes $H(Y_i)$); averaging gives $t \cdot H(Y_i)$.
- $H(A \mid X_{t,i}) \le H_2(t)$, with equality **iff the prior is uniform**. Under uniform prior, $X_{t,i}$ carries no information about $A$ (rare and frequent observations are equally likely under either arm), so $H(A \mid X_{t,i}) = H(A) = H_2(t)$. Under non-uniform prior, $X_{t,i}$ informs $A$ (e.g., observing a rare token is evidence against resampling, since resamples are uniform), so the entropy drops below $H_2(t)$.
- $H(A \mid Y_i, X_{t,i}) \approx 0$ for large $N$.

Combining: $H(Y_i \mid X_{t,i}) \le H_2(t) + t \cdot H(Y_i)$ for any prior, with equality under uniform prior. Substituting $H(Y_i) = \log N$ recovers the uniform-prior closed form.

So $H_2(t) + t \cdot H(Y_i)$ is a **prior-aware upper bound** that's tighter than $H_2(t) + t \cdot \log N$ whenever the empirical prior is non-uniform (i.e., always, for real data). The $H_2(t)$ term itself is prior-independent — it comes from the channel's binary "which arm fired" structure, not from any assumption about $Y_i$. Only the second term carries the prior dependency, and there `t \cdot H(Y_i)` is the natural quantity.

### Sequence-level result (n positions, independent uniform corruption)

If positions are independent (both in the data prior and in the corruption) and uniform corruption is applied i.i.d. per position with rate $t$:
$$
H(Y_{1:n} \mid X_{t, 1:n}) \le \sum_{i=1}^n H(Y_i \mid X_{t,i}) \le n \cdot [H_2(t) + t \cdot H(Y_i)],
$$
where the right-hand bound is tight under uniform prior (and recovers $n \cdot [H_2(t) + t \log N]$ when $H(Y_i) = \log N$). Same caveats as masking: real data has cross-position correlations so the true joint conditional entropy is smaller than the per-position sum.

## Entropy under Gaussian corruption

### Per-position derivation

For an ordinal category (pitch / velocity / duration / time-shift), treat the vocabulary as $N$ integer-spaced points on a continuous axis. The forward (additive-Gaussian) kernel is
$$
X_{t,i} = Y_i + \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \sigma^2(t)),
$$
where $\sigma(t)$ is a chosen schedule. The conditional density of $X_{t,i}$ given $Y_i$ is
$$
f(X_{t,i} = x \mid Y_i = y) = \frac{1}{\sqrt{2\pi \sigma^2}} \exp\!\left(-\frac{(x - y)^2}{2 \sigma^2}\right).
$$
Unlike mask/uniform, $X_{t,i}$ here is continuous (we'll bucket it back to an integer token in practice; see caveats).

**Step 1: marginal of $X_{t,i}$.** A mixture of Gaussians, one component per vocab entry, weighted by the data prior:
$$
f(X_{t,i} = x) = \sum_y p(Y_i = y) \cdot \frac{1}{\sqrt{2\pi \sigma^2}} \exp\!\left(-\frac{(x - y)^2}{2\sigma^2}\right).
$$
Under uniform prior over the $N$ integer-spaced points, this is approximately uniform on $[0, N]$ when $\sigma \gg 1$ (the component Gaussians overlap and fill the interval) and approximately a "Gaussian comb" when $\sigma \ll 1$.

**Step 2: posterior $p(Y_i \mid X_{t,i})$.** Bayes' rule:
$$
p(Y_i = y \mid X_{t,i} = x) = \frac{p(Y_i = y) \exp\!\left(-(x - y)^2 / 2\sigma^2\right)}{\sum_{y'} p(Y_i = y') \exp\!\left(-(x - y')^2 / 2\sigma^2\right)}.
$$
This is a discrete distribution over the vocabulary with masses falling off as $(x - y)^2$ — an observed $x$ localizes $Y_i$ to nearby tokens. Unlike masking (deterministic posterior at unmasked positions) and uniform (residual mass $t/N$ on every alternative), the Gaussian posterior is *concentrated near $x$ but smooth*: nearby tokens get most of the mass, far tokens get exponentially less.

**Step 3: posterior entropy.** No closed form for the discrete $H(Y_i \mid X_{t,i} = x)$ in general. Instead we use the *differential* entropy of the noise channel as an analytic proxy:
$$
h(X_{t,i} \mid Y_i) = h(\epsilon) = \frac{1}{2} \log(2 \pi e \sigma^2).
$$
This is the standard differential entropy of a Gaussian. It plays the analogous role to $H(Y_i \mid X_{t,i})$ in our matching: it measures information loss per position, increasing monotonically in $\sigma$, going to $-\infty$ as $\sigma \to 0$ (no corruption, no uncertainty) and saturating once $\sigma$ exceeds the data spread (full corruption, max uncertainty).

The justification for using $h(\epsilon)$ in place of $H(Y_i \mid X_{t,i})$: under uniform prior on $Y_i$ over $N$ integer-spaced points and moderate $\sigma$ (roughly $1 \lesssim \sigma \lesssim N$), the posterior puts most mass on tokens within $\pm \sigma$ of the observed $x$, so its discrete entropy is approximately $\log$ of the effective support, which is approximately $\frac{1}{2} \log(2 \pi e \sigma^2)$. Outside that regime the proxy is less tight (see caveats).

**Step 4: matched-$\sigma$ formulas.** We choose $\sigma(t)$ so that $h(X_{t,i} \mid Y_i)$ matches a target $H$ curve from the discrete world:

*Mask-matched* (target: $t \log N$):
$$
\frac{1}{2} \log(2 \pi e \sigma^2) = t \log N
\implies
\boxed{\sigma_{\text{mask}}(t) = \frac{N^t}{\sqrt{2 \pi e}}}
$$

*Uniform-matched* (target: $H_2(t) + t \log N$):
$$
\frac{1}{2} \log(2 \pi e \sigma^2) = H_2(t) + t \log N
\implies
\boxed{\sigma_{\text{uniform}}(t) = \frac{N^t}{\sqrt{2 \pi e}} \cdot \exp(H_2(t))}
$$

The ratio is $\sigma_{\text{uniform}} / \sigma_{\text{mask}} = \exp(H_2(t))$, peaking at $\exp(\log 2) = 2$ when $t = 1/2$. Uniform-match needs roughly twice the noise std as mask-match at mid-$t$ to compensate for the extra $H_2(t)$ bits of "is this a corruption?" ambiguity.

### Caveats specific to Gaussian

1. **Differential vs discrete entropy.** $h$ is a density measure: different units, can be negative, doesn't directly correspond to "bits of token uncertainty." We use it as an analogous quantity to $H$, justified for moderate $\sigma$ under uniform prior. Not a literal equality.

2. **Discretization.** In practice $X_{t,i}$ is rounded back to the nearest integer token. For $\sigma \gg 1$ the bin width 1 is small relative to the noise spread, so the continuous approximation is tight. For $\sigma \ll 1$ rounding dominates — but $\sigma \ll 1$ corresponds to very small $t$ (mask-match: $\sigma < 1$ requires $N^t < \sqrt{2\pi e} \approx 4.13$, i.e. $t < \log(4.13)/\log N$), where the corruption is mild and exact-entropy matching matters less.

3. **Saturation.** When $\sigma$ grows large enough that $2\pi e \sigma^2 > N^2$ (i.e., the noise spread exceeds the vocab range), the discrete $H(Y_i \mid X_{t,i})$ saturates at $\log N$ but $h(\epsilon)$ keeps growing. Our formulas overshoot in this regime — for mask-match this is $t > 1$ (out of range), for uniform-match this can happen below $t = 1$. In implementation we may clip $\sigma$ at a max, or accept the overshoot since "more than fully corrupted" is operationally the same as "fully corrupted."

### Sequence-level result (n positions, independent Gaussian noise)

If positions are independent (both in the data prior and in the noise) and noise is i.i.d. per position with std $\sigma(t)$:
$$
h(X_{t, 1:n} \mid Y_{1:n}) = \sum_{i=1}^n h(X_{t,i} \mid Y_i) = \tfrac{n}{2} \log(2 \pi e \sigma^2(t)).
$$
Under matched $\sigma$ this equals $n \cdot t \log N$ (mask-match) or $n \cdot [H_2(t) + t \log N]$ (uniform-match), placing Gaussian corruption on the same per-position upper-bound line as the discrete methods. Cross-position correlations in real data again make the true sequence-level $H(Y_{1:n} \mid X_{t, 1:n})$ smaller than this sum; the gap is method-dependent (Gaussian's smooth posterior leaks less "is-this-position-corrupted" info than mask, more than uniform).

---

# Entropy and Information Loss
## Core quantities

For discrete random variables `X, Y` over finite alphabets with joint distribution `p(x, y)`:

### Entropy `H(X)`
```
H(X) = − Σ_x p(x) · log p(x)
```
The average uncertainty about `X` before observing anything. Equals `log(N)` (max) when `X` is uniform over an alphabet of size `N`; equals `0` when `X` is deterministic.

### Conditional entropy `H(X | Y)`
```
H(X | Y) = Σ_y p(y) · H(X | Y = y)
        = − Σ_{x,y} p(x, y) · log p(x | y)
```
The average uncertainty about `X` that remains *after* observing `Y`.
Bounded: `0 ≤ H(X | Y) ≤ H(X)`. Lower bound = `Y` determines `X`;
upper bound = `Y` says nothing about `X`. **This is our information-loss metric for corruption**: `H(X | X̃)` is how much uncertainty about the clean token `X` is left after seeing the corrupted token `X̃`.

### Joint entropy `H(X, Y)`
```
H(X, Y) = − Σ_{x,y} p(x, y) · log p(x, y)
```
The total uncertainty in the pair. Chain rule: `H(X, Y) = H(X) + H(Y | X) = H(Y) + H(X | Y)`. Useful as scaffolding for deriving the others.

### Mutual information `I(X; Y)`
```
I(X; Y) = H(X) − H(X | Y)
       = H(Y) − H(Y | X)
       = H(X) + H(Y) − H(X, Y)
       = Σ_{x,y} p(x, y) · log[ p(x, y) / (p(x) · p(y)) ]
```
The average amount of information that observing `Y` gives you about `X` (and symmetrically). Bounded: `0 ≤ I(X; Y) ≤ min(H(X), H(Y))`. Zero when `X ⊥ Y`; equals `H(X)` when `Y` determines `X`.

## How they relate (one picture)

```
H(X)    = H(X | Y) + I(X; Y)
H(Y)    = H(Y | X) + I(X; Y)
H(X, Y) = H(X) + H(Y) − I(X; Y)
        = H(X | Y) + H(Y | X) + I(X; Y)
```

So **`I(X; Y) = H(X) − H(X | Y)`** — information gained from observing
`Y` is exactly the uncertainty about `X` that goes away. For corruption analysis, with `X` fixed by the data distribution, **matching `H(X | X̃)` across methods is equivalent to matching `I(X; X̃)`** — they differ only by the constant `H(X)`.

## Continuous-variable analog (differential entropy)

For a continuous `X` with density `f(x)`:
```
h(X) = − ∫ f(x) · log f(x) dx
```
Same algebra as discrete `H`, but the value can be negative (it's a density, not a probability) and isn't a literal "bits of uncertainty" count. Used in our work for the **Gaussian approximation**:

For `X ~ N(0, σ²)`:
```
h(X) = ½ · log(2πe · σ²)
```
This is the formula behind `H(X | X̃) ≈ ½ · log(2πe · σ²)` for our
discretized-Gaussian corruption — we treat the rounded noise as approximately continuous for σ ≫ 1, where the rounding bins are small relative to the noise spread.
