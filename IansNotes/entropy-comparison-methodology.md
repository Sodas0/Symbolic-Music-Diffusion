# Entropy-Curve Comparison Methodology

How we compare corruption methods (mask, uniform, Gaussian variants) on an information-theoretic axis. Step-by-step protocol with literature precedent for each design choice. Companion to:
- `entropy-and-info-loss.md` (per-position H derivations)
- `gaussian-corruption-options.md` (catalog of corruption methods)
- `citations.md` (full reference list with summaries)

## Goal

For each corruption method `m` and each corruption level `t ∈ [0, 1]`, quantify how much information about the clean sequence the channel preserves, then compare methods at matched information levels. This isolates *structural* differences between corruption families (locality, identifiability, posterior shape) from differences in *how much* they destroy.

The quantity of ultimate interest is the sequence-level joint conditional entropy:
$$
H_m(Y_{1:n} \mid X_{t,1:n}).
$$
It has no closed form under correlated data priors. We design against the per-position surrogate analytically and measure the joint empirically.

## Step-by-step protocol

### Step 1: Pick a reference curve
Choose either the mask or uniform reference for `H(Y_i | X_{t,i})(t)`. Both are computed **exactly under the empirical prior** for our data:

- **Mask-matched**: `H(Y_i | X_{t,i}) = t · H(Y_i)`, **exact for any data prior** by closed form. `H(Y_i)` is computed empirically per category from the training data. (`t · log(N)` is the uniform-prior special case, kept only as a reference value.)

- **Uniform-matched**: `H(Y_i | X_{t,i}) = H_uniform_exact(t)`, **exact under the empirical prior** via the `O(N)` decomposition `H(Y_i) − H(X_{t,i}) + H(X_{t,i} | Y_i)` (see "Exact uniform-corruption H under empirical prior" subsection below for the formula and implementation). Computed once at training startup per category and stored as a lookup table over t. The closed-form upper bound `H₂(t) + t · H(Y_i)` (large-N approximation, exact under uniform prior) is kept as an analytic reference but is **not** the calibration target.

Derivation in `entropy-and-info-loss.md`; source: D3PM Appendix A.7 for mask, our uniform-kernel analog of the same.

Both references are now prior-exact, so the choice between them is about *which corruption channel* serves as the comparison anchor (mask: absorbing kernel; uniform: replacement kernel) rather than about which formula is tighter. Use mask as the default — it has the cleaner analytic form and is the more commonly cited reference in discrete diffusion.

### Step 2: Parameterize each candidate method to match
For each non-reference method, derive the schedule parameter (σ(t) for Gaussian, gate rate f(t) for sparse Gaussian, etc.) that makes its per-position H match the reference curve at every t.

For D2 specifically, set σ so that `½ log(2πe σ²)` equals the reference target at each t:
- **Mask-match (empirical prior)**: `σ(t) = exp(t · H(Y_i)) / √(2πe)` where `H(Y_i)` is the empirical per-category entropy. Reduces to `σ(t) = N^t / √(2πe)` only under the uniform-prior special case.
- **Uniform-match (empirical prior)**: `σ(t) = exp(H_uniform_exact(t)) / √(2πe)` with `H_uniform_exact(t)` from the Step 1 lookup table.

Numerical inversion of the target curve is used for other Gaussian variants (e.g., S-family sparse Gaussians) where no closed form is available.

### Step 3: Verify analytic match
Plot all methods' per-position H curves vs t. Confirm methods intended to be matched agree across t to within a chosen tolerance (e.g., < 0.05 nats). This is the design-time sanity check.

### Step 4: Train one denoiser per method and evaluate
Use identical model architecture, optimizer, and training compute across methods. Evaluate on held-out data and downstream generative quality. These standard metrics are what the comparison is built on; the per-position H matching (Steps 1–3) is the design-time fairness anchor that justifies treating the held-out comparison as apples-to-apples.

Per-position H matching has direct literature precedent as a design target in discrete diffusion (D3PM A.7), with recent work (DUS, Lavenant–Zanella; cited below) explicitly characterizing the per-position-vs-joint gap. The combination of (a) literature-supported per-position matching and (b) standard held-out / generative evaluation is sufficient for a defensible fair comparison; the optional entropy-gap measurement below adds theoretical interpretation but is not necessary for the comparison itself.

## Optional: Sequence-level entropy-gap interpretation

The protocol above (Steps 1–4) is sufficient for fair comparison. The steps below are an optional theoretical extension that re-frames the held-out cross-entropy as a sequence-level joint conditional entropy estimate, and uses it to quantify method-specific cross-position info leakage. Include in the paper only if the entropy-gap framing is load-bearing for the narrative — see "Why we can approximate sequence-level H using per-position H" below for what this framing provides.

### Optional Step 5: Read the converged cross-entropy as the empirical sequence-level joint H
The training/held-out loss is already an upper-bound estimator of the joint conditional entropy. At convergence with sufficient capacity:
$$
L_m(t) \;=\; -\mathbb{E}\big[ \log p_\theta(Y_{1:n} \mid X_{t,1:n}) \big] \;\longrightarrow\; H_m(Y_{1:n} \mid X_{t,1:n}) + \mathrm{KL}(p_{\text{data}} \| p_\theta).
$$
Define `\hat H_m(t) := L_m(t)`. No extra instrumentation needed — the loss curves are already logged in Step 4.

### Optional Step 6: Compute the empirical entropy gap
$$
\hat\Delta_m(t) \;:=\; \underbrace{\sum_i H(Y_i \mid X_{t,i})}_{\text{Step 1/2 target}} \;-\; \underbrace{\hat H_m(t)}_{\text{from Step 5}}.
$$
Always ≥ 0 (modulo model-capacity slack). Quantifies how much cross-position information a converged denoiser can exploit beyond what per-position info-loss accounts for. Computed as a single subtraction post-hoc; no separate measurement.

### Optional Step 7: Compare methods at matched per-position H via the empirical curves
Plot `\hat H_m(t)` or `\hat\Delta_m(t)` curves across methods. Methods with matched per-position design targets that produce closely-tracking empirical curves are sequence-level-equivalent at our design points; divergence reveals method-specific cross-position info leakage (predicted ordering: mask leaks most, then Gaussian, then uniform).

If Steps 5–6 are skipped, an equivalent design-time comparison is already produced in Step 3 (plotting analytic per-position H curves across methods). The held-out loss comparison from Step 4 then serves as the empirical comparison without explicit entropy-gap framing.

## Why we can approximate sequence-level H using per-position H

The sequence-level joint conditional entropy is upper-bounded by the per-position sum:
$$
H(Y_{1:n} \mid X_{t,1:n}) \;=\; \sum_i H(Y_i \mid Y_{<i}, X_{t,1:n}) \;\le\; \sum_i H(Y_i \mid X_{t,i}).
$$
First equality is the chain rule; inequality is monotonicity of entropy under conditioning. So the per-position sum is always a valid upper bound — never an underestimate. The gap depends on the data prior's cross-position correlation and on each method's identifiability profile.

**Literature precedent for using per-position H as the design surrogate:**

- **D3PM (Austin et al. 2021), Appendix A.7** ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006)): designs noise schedules at the **per-token marginal entropy** level, with `p(x_0)` defined as "the distribution of a randomly chosen token in the data" estimated by empirical token frequencies. Direct precedent for per-position H as the design target in discrete diffusion. Applied to images and text (both correlated) without engaging with the joint-vs-marginal gap.

- **DUS (Luxembourg et al. 2025)** ([arxiv 2506.19037](https://arxiv.org/abs/2506.19037)): formalizes the **entropy gap** `Δ(I_t; S_t) := Σ H(X_i | S_t) − H(X_{I_t} | S_t) ≥ 0` (Lemma 3.3, Corollary 3.4) and argues the per-position sum is a "tractable surrogate for the intractable joint." Their setting is reverse-sampling parallel unmasking, but the gap is the same mathematical object that appears in our forward design problem.

- **Lavenant & Zanella 2025** ([arxiv 2510.25544](https://arxiv.org/abs/2510.25544)): defines the gap as a **conditional total correlation** `TC_π(z_k | x_{z<k}) = KL(π(x_{z_k}|x_{z<k}) ‖ ⊗_i π(x_i|x_{z<k}))` of the data prior. Their factorization error scales with this quantity. Provides explicit information-theoretic vocabulary for the cross-position structure the per-position surrogate omits.

Across these: per-position H is the **established analytic design target** in discrete diffusion, with the joint-vs-marginal gap recognized in the recent literature as a quantifiable approximation cost — exactly the framing we adopt.

## How we get the per-position H approximation

For each corruption method, derive `H(Y_i | X_{t,i})` in closed form under the uniform-prior approximation. Summary (full derivations in `entropy-and-info-loss.md`):

| Method              | Per-position H        | Prior assumption                                                                                                                                  |
| ------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Masking             | `t · H(Y_i)`          | **None** (exact for any prior). D3PM A.7.                                                                                                         |
| Uniform             | `H₂(t) + t · H(Y_i)`  | Exact under uniform prior; valid upper bound otherwise (large N). Exact value for any prior is cheaply computable (see "Exact uniform H" below).  |
| Gaussian (additive) | `½ · log(2πe · σ²)`   | **None** for the differential entropy itself; the matching target may invoke a prior assumption.                                                  |

For D2 (the principled dense-Gaussian variant), set σ so the differential entropy matches the reference curve:

- **Mask-match** (target `t · H(Y_i)`, prior-free):
  $$
  \sigma(t) = \frac{\exp(t \cdot H(Y_i))}{\sqrt{2\pi e}}
  $$
  Under uniform prior `H(Y_i) = log(N)` and this reduces to `σ(t) = N^t / √(2πe)`. For non-uniform empirical priors, compute `H(Y_i)` per category from training data and use the general form; resulting σ values are smaller than the uniform-prior upper bound.

- **Uniform-match** (target `H₂(t) + t · H(Y_i)`, upper-bound version):
  $$
  \sigma(t) = \frac{\exp(H_2(t)) \cdot \exp(t \cdot H(Y_i))}{\sqrt{2\pi e}}
  $$
  Under uniform prior `H(Y_i) = log(N)` and this reduces to `σ(t) = exp(H₂(t)) · N^t / √(2πe)`. The `H₂(t)` factor (≤ 2 at t = 1/2) is the channel-level "which arm" contribution, prior-independent. **Prefer the exact-prior version below for sharper matching.**

- **Uniform-match, exact** (target `H_uniform_exact(t)`, see next subsection):
  $$
  \sigma(t) = \frac{\exp(H_{\text{uniform exact}}(t))}{\sqrt{2\pi e}}
  $$
  Uses the exact per-position H of uniform corruption under the empirical prior — no upper-bound looseness. Computed via lookup table at training startup.

### Exact uniform-corruption H under empirical prior

The closed-form `H₂(t) + t · H(Y_i)` is an upper bound under non-uniform prior, but the exact per-position H is cheaply computable from the empirical prior. Use the decomposition:
$$
H(Y_i \mid X_{t,i}) \;=\; H(Y_i) \;-\; H(X_{t,i}) \;+\; H(X_{t,i} \mid Y_i)
$$

Each piece is direct:

1. **`H(X_{t,i} | Y_i)`** is the channel-level entropy of the uniform-corruption kernel, prior-independent. Exact form: `−p log p − (N−1) q log q` with `p = (1−t) + t/N` and `q = t/N`. Large-N approximation: `H₂(t) + t · log N`.

2. **`H(Y_i)`** is the empirical entropy of clean tokens per category, computed once from training data.

3. **`H(X_{t,i})`** is the entropy of the corrupted marginal `p(X_{t,i} = v) = (1−t) · p(Y_i = v) + t/N`, also computed directly from the empirical prior.

#### Implementation

```python
# Once at training startup, per category:
p_Y = empirical_histogram(training_data)        # shape (N,), sums to 1
H_Y = -np.sum(p_Y * np.log(p_Y + 1e-12))         # scalar

def H_uniform_exact(t, N, p_Y, H_Y):
    p_Xt = (1 - t) * p_Y + t / N                 # mixture marginal
    H_Xt = -np.sum(p_Xt * np.log(p_Xt + 1e-12))
    p_kernel = (1 - t) + t / N                   # "stay" mass per row
    q_kernel = t / N                              # "go elsewhere" per row
    H_X_given_Y = (-p_kernel * np.log(p_kernel)
                   - (N - 1) * q_kernel * np.log(q_kernel))
    return H_Y - H_Xt + H_X_given_Y
```

`O(N)` per t-value. For our N ≈ 100–128 this is microseconds. Precompute a lookup table over a t-grid (e.g., 200 values), interpolate at training/sampling time.

#### Why this matters for D2 calibration

Using the upper-bound formula `H₂(t) + t · H(Y_i)` as D2's uniform-match target means D2's σ is sized to match an upper bound, not uniform's actual per-position H. So D2-uniform-matched would destroy somewhat *more* info per position than uniform itself under empirical priors — the methods aren't actually at equal per-position H.

Using `H_uniform_exact(t)` as the matching target eliminates this gap. D2-uniform-matched then has the same status as D2-mask-matched: matching D2's continuous-Gaussian approximation to an exact reference value, with only the discrete-vs-continuous bin-effect approximation remaining.

**Recommendation:** use `H_uniform_exact(t)` (computed as above) as the D2 uniform-match target, not the closed-form upper bound. The upper-bound form is kept in the table for analytic clarity but should not be the calibration target.

**Literature precedent for these specific computations:**

- **D3PM Appendix A.7** ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006)): full derivation of `I(x_t; x_0) = (1 − m_t) · H(x_0)` for the absorbing/masking kernel, equivalently `H(x_0 | x_t) = m_t · H(x_0)`. Source for the masking formula and for the per-token framework.

- The uniform-kernel analog is derived in `entropy-and-info-loss.md` from D3PM's marginals; D3PM notes uniform-kernel analysis as future work.

- The Gaussian differential entropy formula `½ log(2πe σ²)` is the standard textbook result; we use it as the per-position info-loss anchor for ordinal-Gaussian corruption.

For non-uniform priors (real music data): the mask reference is already prior-exact via empirical `H(Y_i)`. The uniform reference can be computed exactly via the lookup-table procedure above (`O(N)` per t). Monte Carlo is only needed for more complex kernels (e.g., sparse-Gaussian variants in the S-family) where direct computation isn't as clean.

## How we read empirical cross-entropy as a sequence-level H estimate

*(Supporting material for the optional entropy-gap interpretation in Steps 5–7. Not needed if those steps are skipped.)*

The optional Step 5 treats the converged denoiser cross-entropy as an estimator of joint H. The justification is standard but worth making explicit:

At convergence with the cross-entropy training objective, `L_m(t) = H_m(Y_{1:n} | X_{t,1:n}) + KL(p_{\text{data}} \| p_\theta)`. The KL term is ≥ 0, equals 0 at the Bayes-optimal denoiser, and shrinks as the model converges. So:
- `L_m(t) ≥ H_m(Y_{1:n} | X_{t,1:n})` always (upper bound).
- Equality holds at the Bayes-optimal denoiser.
- Practical capacity-and-training-time matters: `L_m(t)` overestimates `H_m` by an amount that may differ across methods (the "model-capacity confound").

This interpretation is implicit in the discrete-diffusion literature; both DUS (Luxembourg et al. 2025) and Lavenant & Zanella 2025 treat the cross-entropy loss as an upper bound on joint entropy quantities in their respective analyses. We follow the same reading.

## Why matching entropy curves bolsters cross-method comparison

Without entropy matching, comparing corruption methods at "the same t" confounds *how much* the channel destroys with *how* it destroys. Per-position H matching equalizes the former exactly (marginal channel information content), isolating the latter — locality, identifiability, posterior shape — as the residual experimental signal.

**Literature precedent for this framing:**

- **D3PM (Austin et al. 2021), Appendix A.7** ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006)): designs noise schedules so MI decreases linearly across t. Implicitly argues that matched MI is the right cross-step comparison axis; we extend this to cross-method comparison at fixed t.

- **Stančević et al. 2025 — Entropic Time Schedulers** ([arxiv 2504.13612](https://arxiv.org/abs/2504.13612)): argues explicitly for **equal-information-per-timestep** as the right design criterion. Their framework treats conditional entropy as the time coordinate itself: `T_t = H[x_0] − H[x_0 | x_t] = I[x_0; x_t]`. Same conceptual lens, more general: when comparing methods, comparing at equal information content is the principled axis.

- **InfoNoise (Raya et al. 2026)** ([arxiv 2602.18647](https://arxiv.org/abs/2602.18647)): applies the same logic to training compute allocation; matched entropy-rate is the design criterion for fair compute allocation across noise levels. Establishes that entropy-rate matching is current research practice for noise schedules.

- **Ambrogioni 2025** ([arxiv 2508.19897](https://arxiv.org/abs/2508.19897)): develops broader theory of information dynamics in diffusion, supporting conditional entropy as the natural lens for analyzing and comparing diffusion processes.

- **Pinheiro et al. 2024** ([arxiv 2508.04884](https://arxiv.org/abs/2508.04884)): proves cosine schedule is Fisher-Rao-optimal for masked discrete diffusion. Establishes that entropy-curve matching is **one defensible criterion among several** — Fisher-Rao geometry gives a different optimum. We use entropy-curve matching as the comparison anchor while acknowledging it isn't the unique optimality criterion.

Across the field: matching information curves across methods is the standard way to control for the "how much destroyed" axis when isolating other channel properties. Our cross-method comparison at matched per-position H is a direct application of this framework.

## Caveats

1. **Model-capacity confound (only relevant for optional Step 5):** if the entropy-gap interpretation is used, `L_m(t)` overestimates true joint H when the model hasn't converged or lacks capacity, and the overestimate may differ across methods. Mitigation: train to convergence with sufficient capacity; optionally evaluate with a single "cross-decoder" trained on a mixture of all methods to hold the denoiser fixed; or estimate joint H via a pretrained autoregressive prior on clean data combined with the analytic corruption kernel via Monte Carlo. If Steps 5–7 are skipped (standard held-out / generative evaluation only), this confound doesn't enter.

2. **Uniform-prior approximation (Step 1/2):** the mask reference curve `t · H(Y_i)` is prior-free and exact for any prior. The closed-form uniform reference `H₂(t) + t · H(Y_i)` is exact under uniform prior and a tight upper bound otherwise. **However, the exact uniform per-position H under any empirical prior is also cheaply computable via `O(N)` direct decomposition** (see "Exact uniform-corruption H under empirical prior" subsection). The recommended D2 uniform-match target is this exact value, not the upper-bound closed form. With this in place, no uniform-prior assumption is invoked anywhere in the methodology.

3. **The entropy gap is real and method-dependent:** per-position H matching does *not* equalize sequence-level H exactly. Sequence-level differences across methods at matched per-position H are an expected consequence of method-specific cross-position identifiability — mask leaks most cross-position info, then Gaussian, then uniform. With the optional entropy-gap interpretation (Steps 5–7), this difference is quantified explicitly; without it, the difference shows up as held-out-loss / generative-quality differences that are interpreted as the structural distinction between corruption families. Either way, the fairness of the comparison is provided by per-position matching, not by sequence-level matching.

4. **DUS and Lavenant-Zanella analyze the gap in a sampling-time context** (parallel unmasking and factorized denoiser, respectively), not forward-schedule design. We cite them for the terminology and the formal recognition of the gap. They are not direct precedent for matching per-position H *for forward kernel design*; that specific use is closer to D3PM's framing.
