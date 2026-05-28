# Gaussian Corruption: Methods and Options

Catalog of Gaussian-noise corruption variants worth implementing for this
project. Each entry describes a noise model that materially changes the
forward process — pure diagnostics (loss masking, σ caps used only to
validate a hypothesis) are excluded. Methods that were strictly worse
versions of another method on the list have been merged into the dominant
variant.

The catalog is organized by **noise family**, which is the dominant
structural axis distinguishing the methods:
- **Dense Gaussian (D-family):** every valid position gets noise; one
  scalar knob (σ). Can match at most 1 of the 3 scalar fairness axes.
  Canonical D3PM §4.2 formulation.
- **Sparse Gaussian (S-family):** Bernoulli-gated; un-gated positions
  are exactly clean; two scalar knobs (σ, f). Can match at most 2 of the
  3 scalar axes simultaneously.
- **Mixture noise (M-family):** 3+ knobs (mixture weights, per-component
  noise scales). Can match all 3 scalar axes but at the cost of leaving
  the "Gaussian" noise family. Out of scope for the primary paper;
  included for completeness.

Cross-cutting context:
- All variants operate on **per-(sample, category)** noise levels (pitch,
  velocity, duration, time-shift handled independently), since the categories
  have different ordinal structures.
- "Valid" positions are non-PAD, non-mask, in-category — same gating as the
  current `MaskingCorruption` / `UniformCorruption`.
- "τ" / "t" throughout = the per-(sample, category) conditioning value
  passed to the model as `t_val`. Semantic interpretation differs per variant.
- "N" = category width (pitch=128, velocity=128, duration=106, time-shift=106).
- Rounded Gaussian round-to-zero probability: `P(round(N(0, σ²)) = 0) = erf(0.5/(σ·√2))`.
  Inverse: `σ = 0.5 / (√2 · erfinv(1 − τ))` (this is `solve_std(τ)` in
  `corruptors.py`).
- Four fairness axes are tracked throughout: **Rate** (E[fraction
  changed]), **Displacement** (E[|delta|]), **Information** (H(X | X̃)),
  and **t-distribution** (training-time distribution of t_val).
- **Information reference curves:** the two existing baselines have
  *different* H(X | X̃)(t) curves, by an `H₂(t)` gap:
  - **Mask** (absorbing kernel): `H(X | X̃) = t · log(N)` — exact, under
    any data prior; the curve is set by "fraction of positions masked"
    contributing `log(N)` each and zero from non-masked positions.
  - **Uniform** (replacement kernel): `H(X | X̃) ≈ H₂(t) + t · log(N)`
    under a uniform data prior at large N, where `H₂(t) = −t·log t −
    (1−t)·log(1−t)` is the binary entropy of "was this token resampled
    or not." Derived in 3 lines from D3PM's q(x_t | x_0) for the uniform
    kernel ([Austin et al. 2021](https://arxiv.org/abs/2107.03006),
    Appendix A.7), which only carries out the explicit derivation for
    the masking case but provides the marginals needed for the uniform
    analog.
  - The two curves coincide at `t ∈ {0, 1}` and diverge by at most
    `log(2) ≈ 0.693` nats at `t = 0.5`. For our categories (`N ≈ 100`,
    `log(N) ≈ 4.6` nats), the gap is at most ~15% of the total at the
    midpoint, so it's small but not zero.
  - **Convention in this doc:** when a method is described as
    "H-matched" without qualifier, it means mask-matched (the cleaner,
    exact reference). Info-matched methods that admit both targets (D2
    in particular) are configurable; see their entries.

---

## Summary table

| ID  | Method                               | Family  | t_val meaning              | Status                                 |
| --- | ------------------------------------ | ------- | -------------------------- | -------------------------------------- |
| D1  | τ-uniform `solve_std`                | Dense   | fraction changed           | **naive baseline** (primary experiment) — natural MDLM analog; included to show H-undershoot motivates the principled fix |
| D2  | MI-matched (mask or uniform; `σ = N^t / √(2πe)` for mask) | Dense   | information destroyed      | **primary principled dense** (primary experiment) — H-curve exact (mask) or close (uniform, off by `H₂(t)`), info-matched, configurable target |
| D3  | E[\|delta\|]-matched                 | Dense   | displacement budget        | good follow-up — displacement-axis lens; supplementary fairness figure |
| D4  | σ-distribution + τ-derived t_val     | Dense   | fraction changed           | probably ignore — t-dist mismatch makes it worse than D1 as a baseline |
| D5  | ELBO-derived σ schedule              | Dense   | typically fraction changed | follow-up / separate paper |
| S1  | Bernoulli-gated, rate ∩ information  | Sparse  | t (joint)                  | **primary principled sparse** (primary experiment) — H-curve exact, rate + info matched |
| S2  | Bernoulli-gated, t=displacement      | Sparse  | displacement budget        | probably ignore — subsumed by S5 or S6 |
| S3  | Bernoulli-gated, t=information       | Sparse  | information destroyed      | probably ignore — subsumed by D2 (dense) or S1 (sparse) |
| S4  | Bernoulli-gated, τ=rate              | Sparse  | fraction changed           | probably ignore — subsumed by S1 |
| S5  | Bernoulli-gated, rate ∩ displacement | Sparse  | t (joint)                  | good follow-up — sparse displacement-axis double-match |
| S6  | Bernoulli-gated, disp ∩ information  | Sparse  | t (joint)                  | good follow-up — exact-H, no-rate-match niche |
| M1  | 3-component mixture                  | Mixture | varies                     | follow-up / out of scope for primary paper |

## Matching-axis matrix (vs. Uniform)

| ID  | Method                               | Rate | Displacement | Information | t-dist |
| --- | ------------------------------------ | :--: | :----------: | :---------: | :----: |
| D1  | τ-uniform `solve_std`                |  ✓   |      ✗       |      ✗      |   ✓    |
| D2  | MI-matched                           |  ✗   |      ✗       |      ✓      |   ✓    |
| D3  | E[\|delta\|]-matched                 |  ✗   |      ✓       |      ✗      |   ✓    |
| D4  | σ-distribution + τ-derived           |  ✓   |      ✗       |      ✗      |   ✗    |
| D5  | ELBO-derived                         |  ✗   |      ✗       |      ✗      |   ✓*   |
| S1  | Bernoulli-gated, rate ∩ information  |  ✓   |      ✗       |      ✓      |   ✓    |
| S2  | Bernoulli-gated, t=displacement      |  ✗   |      ✓       |      ✗      |   ✓    |
| S3  | Bernoulli-gated, t=information       |  ✗   |      ✗       |      ✓      |   ✓    |
| S4  | Bernoulli-gated, τ=rate              |  ✓   |      ✗       |      ✗      |   ✓    |
| S5  | Bernoulli-gated, rate ∩ displacement |  ✓   |      ✓       |      ✗      |   ✓    |
| S6  | Bernoulli-gated, disp ∩ information  |  ✗   |      ✓       |      ✓      |   ✓    |
| M1  | 3-component mixture                  |  ✓   |      ✓       |      ✓      |   ✓    |

*D5: ✓ for vanilla τ ~ U(0,1) sampling; ✗ once ELBO-importance weighting reshapes the effective training distribution.

The intrinsic locality/posterior-shape axes can never be matched between
Gaussian-flavored and Uniform corruption — that's the structural
distinction we're empirically comparing, not a fairness criterion we're
controlling for. Even M1 (which matches all three scalar axes) still
differs from Uniform on the intrinsic axes by virtue of having a
locally-peaked component.

## Generation viability (H-curve similarity)

**Working assumption:** **two methods' generation viability is
comparable in proportion to how similar their `H(X | X̃)(t)` curves
are.** Methods whose information-destruction curves agree across the t
range should have comparable training problems — the model encounters
inputs of similar "channel difficulty" at each conditioning value t —
and so should have comparable generation behavior. Methods whose curves
disagree meaningfully will allocate model capacity differently across t
and may differ in generation behavior in proportion.

**Precedent in recent literature.** The `H(X_0 | X_t)` framing is not
ad hoc; it appears explicitly in the discrete-diffusion literature and
in recent work on noise schedules more broadly:
- [Austin et al. 2021 (D3PM)](https://arxiv.org/abs/2107.03006),
  Appendix A.7 ("Mutual-information-based noise schedule") gives the
  explicit `I(x_t; x_0) = (1 − m_t) · H(x_0)` derivation for the
  absorbing/masking kernel — equivalently `H(X_0 | X_t) = m_t · H(x_0)`,
  which under a uniform prior on X reduces to `t · log(N)`. The paper
  proposes designing noise schedules so the mutual information
  decreases linearly in t, making this the canonical "match H to a
  reference curve" framework for discrete diffusion. They note that
  the uniform-kernel case (the H₂(t) + t·log(N) form) is different and
  "leave further investigation to future work" — i.e., we derive that
  case ourselves above.
- [Raya et al. 2026](https://arxiv.org/abs/2602.18647) ("InfoNoise:
  Information-Guided Noise Allocation for Efficient Diffusion
  Training") uses the conditional entropy rate `dH[x_0 | x_σ]/dσ` of
  the variance-exploding Gaussian forward process as a data-dependent
  diagnostic for reallocating training compute across noise levels.
  Continuous-domain framework using sample-level differential entropy
  (`x_0` is the full image/sequence vector) and the I-MMSE identity;
  applies to discrete data via continuous embedding. Closest to a
  training-time analog of Stančević's inference-time framework.
- [Stančević et al. 2025](https://arxiv.org/abs/2504.13612) ("Entropic
  Time Schedulers for Generative Diffusion Models") makes
  `ϕ(t) = H[x_0 | x_t]` the *time coordinate* itself, with the
  identity `T_t = H[x_0] − H[x_0 | x_t] = I[x_0; x_t]`. Their
  framework is continuous-domain but their argument (each timestep
  should contribute an equal amount of information) is the same
  conceptual lens.
- [Ambrogioni 2025](https://arxiv.org/abs/2508.19897) ("The Information
  Dynamics of Generative Diffusion") develops a broader theory of
  conditional-entropy production during generation.

So **using `H(X | X̃)(t)` to compare corruption schedules is current
research practice**, and there's independent theoretical motivation for
treating linear-in-t H as a candidate target (Stančević's
equal-information-per-timestep argument; Hang's uniform-entropy-rate
diagnostic).

**But linear-in-t is not the only candidate, and Uniform is not
assumed to be optimal.** The literature is not unified:
- For masked discrete diffusion specifically, the cosine schedule (not
  linear in t) is Fisher-Rao-optimal under recent analysis
  ([Pinheiro et al. 2024](https://arxiv.org/abs/2508.04884)).
- EDM ([Karras et al. 2022](https://arxiv.org/abs/2206.00364)) uses a
  log-normal σ distribution rather than uniform-in-t.
- The optimal schedule depends on data, model, and loss formulation;
  even resolution matters for image diffusion ([Hoogeboom et al.
  2023](https://arxiv.org/abs/2301.11093)).

So our framing is: **H-curve similarity to Uniform predicts training
*and generation* behavior similar to Uniform** — which is what we want
for cross-method fairness analysis. It does *not* claim that Uniform's
H curve is the optimum across all possible schedules; that's a separate
research question.

**Why H-curve similarity predicts viability similarity:**
- *At t = 1*: if two methods both have `H ≈ log(N)`, both reach a
  uniform-marginal forward distribution at max t — i.e., both have a
  reachable sampling prior. If both have the same sub-maximal H at t=1,
  both face the same prior-reachability situation (possibly degraded,
  but degraded the same way).
- *At intermediate t*: matching H means the channel destroys
  information at the same rate, so denoising at each t has comparable
  difficulty. Model capacity ends up allocated across t in similar
  proportions.
- *At t = 0*: `H = 0` for any reasonable method. Trivially matched.

If two methods have closely-matched H-curves and one is known to
generate, that's evidence the other should too. If they diverge, the
divergence tells you *where* in the t range generation behavior may
differ — useful diagnostic information but not by itself a failure
prediction.

**What this approximation misses:**
- **Posterior shape.** Two channels can have identical `H(X | X̃)` but
  very different posterior structure (Uniform's posterior is flat over
  vocab; Gaussian's is locally peaked). This affects sample *quality*
  but not viability — both posterior shapes are learnable in principle.
- **Empirical optimization dynamics.** Some channels may be easier or
  harder for a real neural net to learn even at matched H. Has to be
  determined empirically.
- **Whether Uniform itself is optimal.** Uniform may not be the best
  H-curve for symbolic music; cosine or some other shape might
  outperform both Uniform *and* any Gaussian variant. The table below
  doesn't address that question — it only asks "how close is each
  Gaussian method to behaving like Uniform."

So treat H-curve similarity as a strong predictor of "will this method
generate similarly to the comparison baseline" and a weaker predictor of
"how good the samples will be in absolute terms." Methods that pass the
similarity check still need actual training and sample-quality
evaluation. Methods that fail it (large H-curve divergence) may still
generate well if their specific curve happens to be a better fit to the
data than Uniform's — divergence is a diagnostic flag, not a
disqualification.

### H-curve similarity to Uniform

Uniform is the baseline for comparison because (a) it's already the
fairness reference for the rate / displacement / information axes
elsewhere in this doc, and (b) we'll be training on Uniform anyway as
one of the two existing baselines. Closeness to Uniform here means
"behaves similarly to Uniform on training", *not* "is optimal." A
method with very different H from Uniform may still generate well — the
divergence just means it presents the model with a different
information-destruction profile across t.

**Reference curves (the two baselines):**

| ID | Method | Match | Specifics |
|---|---|---|---|
| Mask | (baseline) | exact | `H = t · log(N)` by definition; pad/non-mask positions contribute 0, mask positions contribute log(N) each. Derivation in D3PM Appendix A.7. |
| Uniform | (baseline) | exact (large-N approx) | `H ≈ H₂(t) + t · log(N)` under uniform data prior; the `H₂(t)` term is the "did this token get resampled" bit. Differs from Mask by ≤ log(2) ≈ 0.693 nats, peaked at t = 0.5. |

**Gaussian methods compared to a chosen reference curve (mask unless noted):**

| ID | Method | Match | Specifics |
|---|---|---|---|
| D1 | τ-uniform `solve_std` | endpoints only | H = 0 at t = 0 and H ≈ log(N) at τ = 1 (via σ clamping), but the curve **under-shoots** in the middle: at τ = 0.5, H ≈ 0.5·log(2πe·0.74²) ≈ 1.12 vs Mask's ≈ 2.43 nats (N = 128, Uniform's ≈ 3.12 nats). Model trains on less-destroyed inputs across most of the t range. |
| D2 | MI-matched (configurable) | **exact** (continuous approx) | `match="mask"`: `σ = N^t / √(2πe)` → H ≈ t · log(N) (matches Mask). `match="uniform"`: `σ = exp(H₂(t)) · N^t / √(2πe)` → H ≈ H₂(t) + t · log(N) (matches Uniform). Differs only at the midpoint, by ≤ log(2) nats. |
| D3 | E[\|delta\|]-matched | endpoints, **over-shoots middle** | σ = t · N / 2.39 grows linearly, so H ≈ log(t · N) + const grows quickly and saturates near max(log(N)) early. At τ = 0.5, N = 128: H ≈ 4.21 vs Mask's 2.43 nats. Model trains on more-destroyed inputs across most of t. |
| D4 | σ-distribution + τ-derived | depends on parameterization | with σ ~ U(0, N): τ_effective heavily skewed; with LogUniform σ: closer to either reference curve. Choose σ-distribution to target H-match if generation matters. |
| D5 | ELBO-derived | depends on derived schedule | by design optimizes a likelihood bound — typically yields a schedule close to H-curve-matched but exact behavior depends on derivation. |
| S1 | Bernoulli-gated, rate ∩ information | **exact** | info match by construction (σ ≈ 0.241·N, f = t makes `H = t · log(N)` exactly). Also matches rate, making it the best H-curve-matched method that also matches a structural fairness axis. |
| S2 | Bernoulli-gated, t = displacement | depends on (σ, f) joint | H varies along the displacement-match curve; some (σ, f) splits closer to Uniform's H than others. |
| S3 | Bernoulli-gated, t = information | **exact** | info match is the construction — `f · 0.5·log(2πe·σ²) = t · log(N)` is exactly the H-curve match condition. |
| S4 | Bernoulli-gated, τ = rate | depends on σ schedule | with constant σ matching D2/S1's σ ≈ 0.241·N: matches Uniform's H curve exactly. With arbitrary σ schedule: arbitrary match quality. |
| S5 | Bernoulli-gated, rate ∩ displacement | close | constant σ ≈ 0.418·N, f = t gives `H = t · 5.40` vs Uniform's `t · 4.85` for N = 128 → slope ratio 1.11. Slightly steeper than Uniform but linear in t, same endpoints. |
| S6 | Bernoulli-gated, disp ∩ information | **exact** | info match by construction; the curve along the joint disp ∩ info solution preserves `H = t · log(N)`. |
| M1 | 3-component mixture | tunable to exact | can be constructed to match Uniform's H curve by design — adding it to the three matched scalar axes is free given the extra knobs. |

**Reading the table:**
- **"exact" methods** (D2, S1, S3, S6, M1) destroy information at the
  same rate as Uniform at every t — their generation behavior should
  closely track Uniform's, whatever that turns out to be. Safest bets
  for "generates approximately like the baseline."
- **"close" methods** (S5) have small constant deviations from Uniform's
  curve. Generation behavior should be approximately Uniform's, with a
  minor possibility that the slope mismatch causes differences at late
  sampling steps.
- **"endpoints-only" methods** (D1, D3) have correct prior at t = 1 and
  correct identity at t = 0, but present a different difficulty
  distribution to the model across the middle of t. D1 trains on easier
  inputs than Uniform across most of t; D3 trains on harder ones.
  Their generation behavior may diverge from Uniform's *in either
  direction* — could be better or worse than Uniform, depending on
  whether Uniform's curve is well-matched to the data in the first
  place. Treat as cases worth running but not necessarily comparable
  on the same axis.
- **"depends on parameterization"** (D4, S2, S4) means the curve is a
  knob you set — if you want behavior similar to Uniform, choose the
  parameterization that targets H-curve similarity; if you want to
  explore an alternative curve, this is where to do it.

**Note on the literature:** the `H(X_0 | X_t)` framing for analyzing
noise schedules has independent support in recent work (cited above in
the framing intro): Stančević et al. 2025 argue specifically for
linear-in-t H curves at inference time, and Raya et al. 2026
(InfoNoise) use the same diagnostic in a continuous-domain framework
to reallocate training compute. But the field is not
unified: cosine schedules ([Nichol & Dhariwal
2021](https://arxiv.org/abs/2102.09672)) outperform linear in image
diffusion, and Pinheiro et al. 2024 proves cosine is Fisher-Rao-optimal
for masked discrete diffusion. So "matches Uniform's H curve" is one
defensible target among several — the right anchor for *this
comparison*, given our existing baselines, but not the unique optimum.

For our purposes that's fine: the table tells us which Gaussian methods
will behave like Uniform on the training problem. Whether Uniform
itself is the best comparison target — versus, say, a cosine-schedule
Gaussian variant — is a question for follow-up work.

## Recommended path

**Primary experiment**: 5-method comparison detailed in
`gaussian-experiments-plan.md`. Headline: **{Masking, Uniform, D1, D2,
S1}**.

1. **Masking, Uniform** — existing discrete-diffusion baselines.
2. **D1** — naive Gaussian; the obvious MDLM analog (τ = E[fraction
   changed]). Included to expose the H-curve undershoot that motivates
   the principled variants.
3. **D2** — primary principled dense Gaussian; H-curve exact (info
   matched), single transition kernel (D3PM §4.2 lineage). Fixes D1's
   H-undershoot. Default `match="mask"` targets `H = t · log(N)` (D3PM
   App. A.7's masking-kernel H-curve); `match="uniform"` adds the
   `H₂(t)` correction to target the uniform-kernel curve instead.
4. **S1** — primary principled sparse Gaussian; H-curve exact, matches
   rate *and* information, structurally analogous to Masking/Uniform
   (exactly-clean un-gated positions). Robustness against the
   dense-vs-sparse confound.

**Narrative**: standard MDLM-analog Gaussian (D1) under-shoots both
reference H-curves (mask and uniform agree at the midpoint to within
~log(2)) in the middle of t; the model trains on easier-than-baseline
inputs and is under-prepared for high-noise sampling. Our two
principled fixes (D2 dense, S1 sparse) match the reference H-curve
exactly and outperform Masking, Uniform, *and* D1. The locality
property of Gaussian noise is doing the work, and the win is robust
across the dense/sparse structural choice.

**Supplementary / follow-up**: see `gaussian-experiments-plan.md` for
the full set of considered methods and the rationale for which to add
if specific reviewer objections arise (D3 for displacement axis, S5 for
sparse displacement, S6 for the "rate match isn't load-bearing"
argument, D5 for follow-up paper on noise-schedule design).

---

# Family I: Dense Gaussian (D-family)

Every valid position receives rounded Gaussian noise N(0, σ²); positions
that round to 0 are unchanged (so the *effective* rate is < 1 even
though the *noise* is dense). One free scalar knob: σ. Can match at most
one of (rate, displacement, information) per t. Canonical D3PM §4.2
discretized-Gaussian formulation.

---

## D1. τ-uniform PositionBased (primary)

**Status:** Currently the recommended primary. Stub at `corruptors.py:270`
(`PositionBasedDiscreteGaussianCorruption`).

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✓ (by construction — τ = E[fraction changed])
- Displacement (E[|delta|]): ✗ (Gaussian deltas are local; concentrated near 0)
- Information (H(X | X̃)): ✗ (Gaussian's posterior is tighter at matched τ)
- t-distribution (training-time dist of t_val): ✓ (τ ~ U(0, 1))

**Idea:** Sample τ ~ U(0, 1) per (sample, category). Compute σ = `solve_std(τ)`.
Add rounded Gaussian noise N(0, σ²) at *every* valid position, then clamp into
the category's id range.

**Why useful:**
- τ has the **same semantic meaning** as `UniformCorruption` and
  `MaskingCorruption`: "expected fraction of positions whose discretized value
  changes." Enables matched-τ cross-method comparison on a single axis.
- Direct lineage from D3PM §4.2 (Austin et al., 2021): "discretized Gaussian" is a recognized noise process for ordinal-categorical state spaces. Defensible to reviewers without inventing a new model.
- Preserves the locality bias that motivates Gaussian over Uniform —
  corrupted positions stay near their original id.

**Known trade-off (treated as a finding, not a bug):** at matched τ, Gaussian's
per-position denoising task is *easier* than Uniform's because the noise is local. With σ ≈ 4 at τ=0.9, ~95% of changes are within ±8 ids. Model can exploit locality and may not need long-range context. This is intrinsic to ordinal-Gaussian noise and is what makes the comparison with Uniform
informative.

---

## D2. MI-matched Gaussian (information-axis fairness lens)

**Status:** Primary principled dense Gaussian (primary experiment).
Configurable to match either of the two reference H-curves (mask or
uniform); see "match parameter" below.

**Controls for (vs. chosen reference: Mask by default):**
- Rate (E[fraction changed]): ✗ (Gaussian touches every position regardless of t)
- Displacement (E[|delta|]): ✗ (different displacement profile at matched information)
- Information (H(X | X̃)): ✓ (by construction — see derivation)
- t-distribution (training-time dist of t_val): ✓ (τ ~ U(0, 1))

**Idea:** Parameterize σ so the per-position conditional entropy
`H(X | X̃)` — equivalently, the mutual information `I(X; X̃)` —
matches a chosen discrete-kernel reference curve at every t. This
isolates the locality / posterior-tightness axis from the rate,
displacement, and t-distribution axes by forcing channel-level
information loss to track the reference.

**Derivation (continuous-prior approximation):**

Gaussian side, every position:
- `H(X | X̃) ≈ 0.5 · log(2πe · σ²)` (differential entropy of N(0, σ²)
  under the rounded-Gaussian kernel; tight when σ ≫ 1).

Two target curves are supported, both derived under a uniform prior
on X:

1. **Mask reference** (`match="mask"`, default):
   `H(X | X̃) = t · log(N)`. Exact for the absorbing kernel
   regardless of data prior — masked positions contribute `log(N)`
   each, non-masked contribute 0. See D3PM, Austin et al. 2021,
   Appendix A.7 ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006))
   for the full derivation via I(x_t; x_0) = (1 − m_t)·H(x_0). Setting
   `0.5 · log(2πe · σ²) = t · log(N)` and solving:
   ```
   σ(t) = N^t / √(2πe)  ≈  N^t / 4.13
   ```

2. **Uniform reference** (`match="uniform"`):
   `H(X | X̃) ≈ H₂(t) + t · log(N)` under a uniform data prior at
   large N (the H₂(t) is the "did this token get resampled" bit for
   the uniform-replacement kernel q(X̃|X) = (1−t)·δ(X̃,X) + t/N; the
   derivation is the uniform-kernel analog of D3PM Appendix A.7's
   masking calculation, which D3PM leaves as "future work"). Setting
   `0.5 · log(2πe · σ²) = H₂(t) + t · log(N)` and solving:
   ```
   σ(t) = exp(H₂(t)) · N^t / √(2πe)
   ```
   where `H₂(t) = −t·log t − (1−t)·log(1−t)` is nat-log binary
   entropy.

The two formulas differ by a factor of `exp(H₂(t))`, peaking at 2× at
t = 0.5 and converging at t ∈ {0, 1}.

**Numerical examples (mask-matched):**
- t = 0:   σ ≈ 0.24  (almost no information destroyed)
- t = 0.5: σ ≈ 2.74  for N=128;  ≈ 2.50 for N=106
- t = 1:   σ ≈ 30.99 for N=128;  ≈ 25.66 for N=106

Uniform-matched values at the midpoint are 2× these.

Sits between D1 and D3 across the t range — smaller σ than D3 at high
t (because Gaussian destroys information faster than displacement
suggests), larger σ than D1 at low t (because tiny σ destroys almost
no information). For non-uniform empirical priors, compute σ(t)
numerically via Monte Carlo per category (sample corruptions, estimate
H(X | X̃), invert to find σ matching the chosen target curve).

**Default choice:** `match="mask"`. Reasons:
- Mask's H-curve is exact (not large-N approximated), so the match
  condition is cleaner.
- Mask is the principled reference for "information loss per t"
  because its H-curve is set by the data prior in a way that's
  invariant to how you describe the corruption — there's no
  data-distribution dependency to second-guess.
- Numerically smaller σ values are friendlier to the rounded-Gaussian
  approximation across the t range.

Use `match="uniform"` when the explicit comparator is Uniform
corruption and the H₂(t) correction matters (e.g., for an ablation
showing the choice of reference curve does or doesn't affect the
result).

**Why useful:**
- The information-theoretic axis is the most fundamental fairness
  criterion for a noise channel: at matched t, both methods destroy the
  same amount of information about the original tokens.
- Cleanly isolates the locality benefit. If Gaussian still outperforms
  Uniform at MI-matched t, the gap is explained by *structure of the
  posterior* (concentrated near the original) rather than by destroying
  less information. This is a publishable claim on its own.
- Complements D3: where D3 matches aggregate id-distance moved, D2
  matches aggregate information lost. Running both as supplementary
  analyses triangulates which fairness axis drives any loss gap.
- Defensible derivation: closed-form, parameter-free (no fitted
  exponent like D4's σ = N · U(0,1)^k), with a one-line theoretical
  justification.

**Caveats / known limitations:**
- **Conditioning-semantics drift:** t now means "fraction of channel
  information destroyed" for D2 but "fraction of positions changed"
  for Mask/Uniform. By construction the number is the same, but the
  thing the model conditions on has shifted meaning across corruptors.
  This is the price of matching H rather than rate; it's the whole
  point of the comparison.
- **σ grows aggressively (N^t):** at high t, σ exceeds the practical
  noise budget where the rounded-Gaussian assumption (no significant
  clamping at category boundaries) holds. Above t ≈ 0.8 the closed
  form overestimates σ and you should fall back to the Monte Carlo
  inversion.
- **Continuous-prior approximation underestimates `H(X | X̃)`** when
  the empirical token prior is concentrated (e.g., velocity skewed
  toward middle values). For rigor, precompute σ(t) numerically per
  category at training-script startup using the empirical prior.
- **t = 0 endpoint:** `σ = N^0 / √(2πe) ≈ 0.24` rather than 0; in
  practice the rounded Gaussian almost always rounds to 0 at this σ,
  so the boundary mismatch is harmless in expectation but worth
  knowing.

**Implementation:** see `D4DiscreteGaussianCorruption` and
`solve_std_info` in `gaussian_corruptors.py`. The corruptor signature
is `D4DiscreteGaussianCorruption(batch, attention_masks, match="mask")`,
with `match` selecting which reference curve to target.

For exact (non-uniform-prior) matching, replace the closed-form
`solve_std_info` with a precomputed lookup table built by Monte Carlo:
```python
# At training-script startup, once per category:
def build_sigma_lookup(empirical_prior, n_tau=100, n_samples=100_000):
    # For each tau in linspace(0, 1, n_tau):
    #   target_H = tau * log(N)        # mask-matched
    #   # or target_H = H_2(tau) + tau * log(N)  # uniform-matched
    #   binary-search σ such that empirical H(X|X̃) = target_H
    # Return interp1d / tensor lookup
    ...
```

**Use case:** report alongside D1 and D3 as the third fairness lens
in the paper. If all three lenses tell the same story (Gaussian beats
Uniform on loss across rate, displacement, *and* information axes),
that's a strong claim. If they disagree, the disagreements reveal
which axis is doing the work.

---

## D3. E[|delta|]-matched Gaussian (secondary analysis lens)

**Status:** Recommended as a *secondary analysis*, not a primary corruptor.

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✗ (Gaussian touches ~98% of positions even at moderate t)
- Displacement (E[|delta|]): ✓ (by construction — E[|delta|] = t·N/3 matches Uniform)
- Information (H(X | X̃)): ✗ (different posterior shape at matched displacement)
- t-distribution (training-time dist of t_val): ✓ (τ ~ U(0, 1))

**Idea:** Parameterize σ to match Uniform's *average token displacement* at
matched t:

```
σ ≈ (t · N / 3) / √(2/π)  =  t · N / 2.39
```

At t = 0.5 with N = 128: σ ≈ 26.8, producing P(round ≠ 0) ≈ 0.98 — ~98% of
positions change, but each only by a little. Uniform at t = 0.5 changes 50% of
positions by ~N/3 each. Same total displacement, distributed differently.

**Why useful:**
- Addresses the "matched τ isn't really fair because Gaussian is locally
  easier" objection by matching a different fairness criterion — total
  information destroyed in id-distance terms.
- Reveals whether the loss-curve gap between Gaussian and Uniform is driven
  by the "noise budget" or by the *distribution* of that budget across
  positions.

**Why not primary:**
- Conditioning semantics drift: t means "displacement budget" for Gaussian
  but "fraction changed" for Uniform/Masking. Breaks the unified-t-axis
  story.
- ~99% positions changing at any non-trivial t contradicts the "matched
  fraction" intuition that's the whole point of cross-method comparison.

**Implementation:** clone `PositionBasedDiscreteGaussianCorruption`, replace
the `solve_std(τ)` call with `σ = τ · N / 2.39`. Run alongside D1 to
produce a supplementary "loss vs E[|delta|]" figure in the paper.

---

## D4. σ-distribution PositionBased (with τ-derived conditioning)

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✓ (model conditions on τ_effective, which equals the rate)
- Displacement (E[|delta|]): ✗
- Information (H(X | X̃)): ✗
- t-distribution (training-time dist of t_val): ✗ (τ_effective distribution depends on chosen σ distribution; not U(0, 1) in general)

**Idea:** Sample σ directly from some chosen distribution over [0, N] (per sample, per category). Add rounded Gaussian noise at every valid position; clamp. Compute `τ_effective = 1 − erf(0.5/(σ·√2))` and pass τ_effective to the model as the t_val.

This is the inverse parameterization of D1: instead of starting from a target change rate τ and deriving σ, start from σ and derive the effective change rate for conditioning. Subsumes the previously-listed
`SDBasedDiscreteGaussianCorruption` (uniform σ) and "skewed σ" variants —
they're all instances of this method with different choices of σ distribution.

**Sub-variants (choice of σ distribution):**
- **σ ~ U(0, N):** the existing `SDBasedDiscreteGaussianCorruption`. Gives a wide noise spectrum but E[τ] ≈ 0.98 — model rarely sees low-corruption
  cases.
- **σ = N · U(0, 1)^k for k > 1:** more mass near σ=0, so the model sees
  more low-corruption cases. Tunable difficulty.
- **σ ~ LogUniform(σ_min, σ_max):** spreads samples evenly on the log scale, giving good coverage of both small and large σ values.
- **σ ~ HalfNormal(scale):** scale chosen to hit a target E[τ].

**Why useful:**
- Trains on a wider distribution of σ values than D1 — especially the
  "noise everywhere is significant" regime that D1 undersamples (since
  τ ~ U(0, 1) → σ < 1 most of the time).
- Keeps the same τ-axis comparability as D1, because the model still
  conditions on τ_effective rather than raw σ.
- Could outperform D1 if iterative sampling needs to handle high-σ noise
  levels that D1 rarely trains on.

**Why not primary:**
- Doesn't have the clean "uniform over the comparison axis" property of D1. Whatever σ distribution you pick, the resulting τ distribution is some non-uniform shape, making cross-method comparison less crisp.
- The "right" σ distribution is empirical — needs justification per task.

**Implementation:** clone `PositionBasedDiscreteGaussianCorruption`, swap
the `corruption_amounts = torch.rand(...)` + `solve_std` step for direct σ sampling, then compute τ_effective = `1 - torch.erf(0.5/(σ·√2))` to use as the conditioning value.

---

## D5. ELBO-derived σ schedule (most principled; research direction)

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✗ (schedule derived from ELBO, not matched to Uniform)
- Displacement (E[|delta|]): ✗ (same reason)
- Information (H(X | X̃)): ✗ (same reason)
- t-distribution (training-time dist of t_val): ✓ for variant (a) with τ ~ U(0, 1) sampling; ✗ for importance-weighted training, where the effective training distribution is reshaped by ELBO weights

Note: this method isn't *trying* to match Uniform on any fairness axis — it's deriving the σ schedule from the variational bound on the Gaussian forward process. Cross-method comparison is not its primary purpose, which is why all matching boxes are unchecked.

**Idea:** Rather than choosing the σ distribution heuristically (uniform, power-law, log-uniform, derived from `solve_std`), *derive* it from the variational lower bound (ELBO) on log p(x₀) for the discretized-Gaussian diffusion process. The ELBO naturally produces a weighting over noise levels that minimizes the variance of the training objective and yields the tightest likelihood bound.

**Background:** In continuous diffusion (DDPM, Ho et al. 2020), training
maximizes a sum of KL terms across timesteps, each weighted by the local
SNR. Variational Diffusion Models (Kingma et al. 2021) showed that the
noise schedule itself can be learned to maximize the ELBO, and that the
optimal schedule depends only on the SNR endpoints. For discrete diffusion, analogous bounds exist — D3PM derives an ELBO for general transition kernels, and SEDD derives one for the score-based formulation. The discretized-Gaussian kernel from D3PM §4.2 admits such a bound and lets us ask: *what distribution over σ values during training is implied by the ELBO?*

Concretely, the ELBO for a T-step discretized-Gaussian forward process
decomposes as:

```
−log p(x₀) ≤ E_q[ KL(q(x_T|x₀) ‖ p(x_T)) (prior term, ~constant) + Σ_{t=2}^T KL(q(x_{t−1}|x_t, x₀) ‖ p_θ(x_{t−1}|x_t)) − log p_θ(x₀|x₁) ]                          (data term)
```

Two ways to use this:

**(a) Importance-weighted training at fixed schedule.**
Pick any σ schedule (say σ ~ U(0, N) for variety), then weight each
training sample's loss by the ELBO term for its σ. This is the approach
DDPM takes — train with simple MSE objective, but the ELBO tells you that
samples with different noise levels should contribute with different
weights to a tight likelihood bound. Implementation: derive the
KL weighting (typically a function of dσ/dt and per-position variance)
and multiply the cross-entropy loss by it at each (sample, position).

**(b) Learn or optimize the schedule directly.**
Following VDM, parameterize the σ schedule as a learnable function of t
(e.g., a small MLP σ(t) or a monotone neural net), and train it jointly
with the denoiser to maximize the ELBO. This gives you the σ
distribution the data itself prefers. More invasive — requires
differentiating through the noise schedule and ensuring monotonicity.

**Why useful:**
- **Most theoretically principled** option in this catalog. The σ
  distribution isn't chosen heuristically; it's the one the variational
  bound says is best for the model you're training.
- Could *uniquely* defend a Gaussian variant against the "why this σ
  schedule and not another?" reviewer question. The answer is "because
  the ELBO derivation gives it to us."
- Connects directly to mainstream diffusion literature (VDM, DDPM
  reweighting, importance sampling for diffusion training). The σ
  schedule becomes a *result*, not a hyperparameter.
- Variant (b) yields data-dependent schedules — symbolic music's
  per-category statistics could imply meaningfully different optimal σ
  distributions for pitch vs duration vs time-shift, learned automatically.

**Why not primary (yet):**
- Materially more work to implement than D1–D4. You need to derive the KL
  terms for the discretized-Gaussian kernel on this categorical-with-ordinal state space, which D3PM does in general form but you'd have to specialize.
- For variant (b), need to handle joint optimization of schedule + denoiser, including stability tricks (e.g., not letting σ collapse to 0 to game the bound).
- Likely diminishing returns if D1 already produces good samples — the
  ELBO-derived schedule might just nudge things by a few percent.
- The cross-method comparison axis becomes less clean: Uniform and Masking
  don't have an obvious analogous ELBO derivation (their forward processes
  are different rate matrices), so apples-to-apples loss comparison gets
  harder. Probably best paired with D4's τ-derived conditioning for the
  reported t_val.

**Use case:** later phase of the project, or as a separate paper. Could
contribute meaningfully to discrete diffusion methodology — there's a real gap in the literature for ELBO-derived schedules on ordinal token spaces. Worth the time if the basic method comparison (D1 vs Uniform vs Masking) yields a publishable result and you want to push further.

**Implementation sketch (variant a, lighter weight):**
1. Define the discretized-Gaussian forward kernel q(x_t | x_{t−1}) and
   tractable posterior q(x_{t−1} | x_t, x_0).
2. Derive (or look up in D3PM/Sohl-Dickstein) the per-timestep KL term as
   a function of (σ_t, model prediction).
3. During training, sample σ as in D4 (uniform or your choice), but multiply
   the cross-entropy loss by the derived ELBO weight at each batch.
4. Compare ELBO numerically across different fixed σ schedules to see
   which is preferred by the data.

---

# Family II: Sparse Gaussian (S-family)

Each valid position is corrupted with Bernoulli probability *f*;
corrupted positions get rounded N(0, σ²) noise; un-gated positions are
**exactly clean** (matching the structural shape of `MaskingCorruption`
and `UniformCorruption`). Two free scalar knobs: (σ, f). Can match up to
2 of (rate, displacement, information) per t.

S2, S3, S4 are single-axis matched (leaving one knob free for
parameterization choice). S1, S5, S6 are double-axis matched (fully
binding both knobs).

---

## S1. Bernoulli-gated, rate ∩ information matched (double-axis)

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✓ (f = t)
- Displacement (E[|delta|]): ✗
- Information (H(X | X̃)): ✓ (f · 0.5·log(2πe·σ²) = t · log(N))
- t-distribution (training-time dist of t_val): ✓ (t ~ U(0, 1))

**Idea:** Set `f = t` (rate match), then solve for σ that makes
information match:
```
f · 0.5·log(2πe·σ²) = t · log(N)
⇒ σ = N / √(2πe)  ≈  0.241 · N   (constant across t!)
```
Both knobs are bound: f varies with t, σ is constant. Conditioning t_val = t.

**Why useful:**
- Matches Uniform on **both** rate and channel information simultaneously.
  Remaining gap must come from displacement or intrinsic axes.
- Alternative double-axis claim to S5. The matched pair (rate ∩ info) is
  more theoretically defensible than (rate ∩ displacement) but less
  intuitive — pick S5 for the "natural" framing, S1 if the
  information-theoretic story is the headline.

**Why not primary:**
- Same constant-σ caveat as S5 — model only sees one noise magnitude per
  category. Iterative sampling risk.
- The information match is less commonly cited as a fairness criterion
  than rate or displacement, so requires more setup in the paper.

**Implementation:**
```python
SIGMA_D = N_BY_CATEGORY / math.sqrt(2 * math.pi * math.e)  # ≈ 0.241 · N, constant
t = torch.rand(B, 4)
f = t                                                       # rate match
sigma = SIGMA_D.expand(B, 4)                                # information match (with f=t)
to_corrupt = bernoulli(f.expand_per_position) & valid
noise = rounded_gauss(sigma.expand_per_position) * to_corrupt
```

---

## S2. Bernoulli-gated, t = displacement budget (single-axis: displacement)

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✗ (rate varies across (σ, f) decompositions at fixed t)
- Displacement (E[|delta|]): ✓ (by construction — σ · f chosen so E[|delta|] = t·N/3, matching Uniform)
- Information (H(X | X̃)): ✗
- t-distribution (training-time dist of t_val): ✓ (t ~ U(0, 1))

**Idea:** Sample t ~ U(0, 1) and decompose into (σ, f) with the constraint
`σ · f · √(2/π) = t · N / 3`  (equivalently  `σ · f = t · N · √(π/2) / 3
≈ 0.418 · t · N`). This makes E[|delta|] per position exactly match
Uniform's at the same t. Conditioning t_val = t. The (σ, f) joint is
the free parameter to study. Sparse-family analog of D3.

**Why useful:**
- Strict generalization of D3 with the same displacement match plus an
  additional structural degree of freedom (the Bernoulli gate).
- Useful for empirically testing whether the (σ, f) decomposition matters
  beyond simple displacement matching — i.e., "does it help to split the
  displacement budget unevenly across positions?"

**Why not primary:**
- If the goal is just displacement matching, D3 is simpler.
- Adds a design choice (the (σ, f) joint).

**Implementation:**
```python
SQRT_PI_OVER_2 = math.sqrt(math.pi / 2)
N = N_BY_CATEGORY                                # [4]
t = torch.rand(B, 4)                             # conditioning t_val
budget = t * N * SQRT_PI_OVER_2 / 3              # σ · f, matches Uniform's E[|delta|]
# Choose how to split budget into (σ, f). Examples:
#   - fixed-f:    f = const,  σ = budget / f
#   - fixed-σ:    σ = const,  f = budget / σ      (clamp f ≤ 1)
#   - balanced:   f = √(budget/N),  σ = budget/f  (keeps σ/N ≈ f)
to_corrupt = bernoulli(f.expand_per_position) & valid
noise = rounded_gauss(sigma.expand_per_position) * to_corrupt
```

---

## S3. Bernoulli-gated, t = information budget (single-axis: information)

**Status:** For completeness. Not a strong candidate — D2 already covers
the dense single-axis information match cleanly; S3 adds the Bernoulli
gate without a clear additional benefit at this single-axis level. Fills
out the matrix symmetrically with S4 and S2.

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✗
- Displacement (E[|delta|]): ✗
- Information (H(X | X̃)): ✓ (by construction — f · 0.5·log(2πe·σ²) = t·log(N))
- t-distribution (training-time dist of t_val): ✓ (t ~ U(0, 1))

**Idea:** Sample t ~ U(0, 1) and decompose (σ, f) on the curve
`f · 0.5·log(2πe·σ²) = t·log(N)`. Conditioning t_val = t. Sparse-family
analog of D2.

The free parameter is the (σ, f) joint along the info-match curve;
typical parameterizations are fixed-σ (with f varying) or fixed-f (with
σ varying). If f = 1 (no gating), reduces to D2.

**Why not pursued:** The double-matched S1 (rate ∩ information) already
exploits both knobs of the sparse family; S3 only uses one. No reason to
prefer S3 over either D2 (simpler, same match) or S1 (same family,
stronger match).

---

## S4. Bernoulli-gated, τ = gate rate (single-axis: rate)

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✓ (Bernoulli rate τ matches Uniform's rate)
- Displacement (E[|delta|]): ✗ (depends on independent σ schedule)
- Information (H(X | X̃)): ✗ (per-corrupted-position channel still locally peaked)
- t-distribution (training-time dist of t_val): ✓ (τ ~ U(0, 1))

**Idea:** Sample τ ~ U(0, 1), use as Bernoulli rate; σ has an independent
schedule (e.g. fixed, or from any distribution in D4). Conditioning t_val = τ.
Most directly comparable to Uniform's parameterization on the rate axis.
Sparse-family analog of D1.

**Why useful:**
- Structural symmetry with Uniform/Masking: un-gated positions exactly
  clean, like under both baselines.
- Tests whether the dense-vs-sparse choice (D1 vs S4) matters at matched
  rate — useful comparison if D1 underperforms in sampling because of its
  "every position gets tiny jitter" property at low τ.

**Why not primary:**
- σ schedule becomes an extra design choice. Without principled
  selection, you're just adding a hyperparameter.
- Loses D1's direct D3PM lineage (compound process, not a single
  recognized rate matrix).

**Implementation:**
```python
gate_rate = torch.rand(B, 4)              # τ
sigma = sample_sigma_from_schedule(B, 4)  # independent
to_corrupt = bernoulli(per_position_rate) & valid
noise = rounded_gauss(sigma_per_pos) * to_corrupt
```

---

## S5. Bernoulli-gated, rate ∩ displacement matched (double-axis)

**Status:** Recommended as the **single strongest fairness check** to add
beyond D1/D2/D3. Cheapest double-axis variant — constant σ, one
Bernoulli gate, no extra knobs to tune.

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✓ (f = t)
- Displacement (E[|delta|]): ✓ (σ · f · √(2/π) = t · N/3)
- Information (H(X | X̃)): ✗
- t-distribution (training-time dist of t_val): ✓ (t ~ U(0, 1))

**Idea:** Set `f = t` (rate match), then solve for σ that makes
displacement also match:
```
σ · f · √(2/π) = t · N/3
⇒ σ = N · √(π/2) / 3  ≈  0.418 · N   (constant across t!)
```
Both knobs are bound: f varies with t, σ is constant. Conditioning t_val = t.

**Why useful:**
- Matches Uniform on **both** "how often" (rate) and "how far" (displacement)
  simultaneously. Any remaining loss gap vs Uniform must come from
  *either* the information axis *or* the intrinsic locality/shape axes —
  a strictly sharper claim than D1 or D3 alone.
- Single most defensible double-axis fairness statement, because the two
  matched moments are the most intuitive ones to a reviewer ("how often
  *and* how much").
- Cheap: σ is constant, so implementation is "clone D1's stub, replace
  `solve_std(τ)` with a constant, add a Bernoulli gate."

**Why not primary:**
- σ is constant across t, so the model never trains on a range of noise
  magnitudes — only a range of noise *sparsities*. This may hurt
  iterative sampling, which typically expects the denoiser to handle
  varying σ. Probably fine for single-step or coarse-step sampling; risk
  is higher for fine multi-step sampling.

**Implementation:**
```python
SIGMA_C = N_BY_CATEGORY * math.sqrt(math.pi / 2) / 3   # ≈ 0.418 · N, constant
t = torch.rand(B, 4)
f = t                                                  # rate match
sigma = SIGMA_C.expand(B, 4)                           # displacement match (with f=t)
to_corrupt = bernoulli(f.expand_per_position) & valid
noise = rounded_gauss(sigma.expand_per_position) * to_corrupt
```

---

## S6. Bernoulli-gated, displacement ∩ information matched (double-axis)

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✗ (varies across t)
- Displacement (E[|delta|]): ✓ (by construction)
- Information (H(X | X̃)): ✓ (by construction)
- t-distribution (training-time dist of t_val): ✓ (t ~ U(0, 1))

**Idea:** No constant-σ solution exists; solve the 2×2 system per t:
```
σ · f · √(2/π) = t · N / 3                   (displacement)
f · 0.5 · log(2πe · σ²) = t · log(N)         (information)
```
The pair (σ(t), f(t)) is a curve in (σ, f)-space. Rate `f(t)` is *not*
matched to Uniform; it's whatever the joint solution yields.
Conditioning t_val = t (the parameter you sampled, not the resulting rate).

**Why useful:**
- The only sparse-family variant matching both of Uniform's
  "what the channel destroys" moments while allowing rate to drift.
- Useful if you want to argue the rate match isn't load-bearing — i.e.,
  "even when rate is unconstrained, matching displacement and information
  gives the same outcome."

**Why not primary:**
- Both knobs vary with t, so the parameterization has no closed form —
  requires a startup lookup table. More complex than S5/S1.
- Feasibility caveats: at small t, the joint solution may require f > 1
  (clamp); at large t, σ saturates against the boundary.
- The unmatched axis (rate) is the most-cited fairness criterion — drops
  out of all your other Uniform comparisons. Hard to defend the choice
  to unmatch it.

**Implementation:**
```python
# Build a (sigma_of_t, f_of_t) lookup once per category by solving the 2x2 system.
# Numerical solve over t ∈ (0, 1). Caveat: feasible only where both targets
# can be hit with f ≤ 1.
sigma_lut, f_lut = build_e_lookup(N_BY_CATEGORY)   # at startup
t = torch.rand(B, 4)
sigma, f = sigma_lut(t), f_lut(t)
to_corrupt = bernoulli(f.expand_per_position) & valid
noise = rounded_gauss(sigma.expand_per_position) * to_corrupt
```

---

# Family III: Mixture noise (M-family)

A 3+ parameter noise channel that can match all 3 scalar fairness axes
(rate, displacement, information) simultaneously. Included for
completeness; **not recommended for the primary paper**.

---

## M1. 3-component mixture (clean / narrow / wide)

**Status:** Brief sketch only. Out of scope for the primary paper.

**Controls for (vs. Uniform):**
- Rate (E[fraction changed]): ✓
- Displacement (E[|delta|]): ✓
- Information (H(X | X̃)): ✓
- t-distribution (training-time dist of t_val): ✓

**Idea:** Per valid position, sample from a 3-component mixture:
- With prob p₀: x̃ = x (clean)
- With prob p₁: x̃ ~ rounded N(x, σ_narrow²)
- With prob p₂: x̃ ~ Uniform(vocab) (or rounded N(x, σ_wide²))

With (p₀, p₁, p₂, σ_narrow, σ_wide) the channel has 3+ effective degrees
of freedom — enough to match all 3 scalar axes at any feasible t.

**Why useful in principle:**
- Demonstrates that the "2-knob ceiling" of S-family is a property of
  the chosen noise family, not a fundamental limit.
- Could provide the strongest possible fairness argument: "we match
  Uniform on every scalar axis simultaneously and *still* outperform it,
  so the win must come from the intrinsic locality / posterior-shape
  axes that are by definition unmatchable."

**Why out of scope:**
- The channel is no longer recognizable as "Gaussian noise on ordinal
  tokens" — it's an engineered mixture. Reviewers will ask why this
  specific mixture and not another, and there's no canonical answer.
- Triple-match introduces 3+ free parameters in the noise spec, each of
  which is a new hyperparameter to tune and justify.
- The intrinsic locality/shape axes still differ from Uniform regardless
  of how many scalar moments you match — matching all 3 scalars doesn't
  make the channel equivalent, so the marginal value over S1/S5/S6 is
  limited.
- Implementation complexity (lookup tables solving 3-eq systems per t,
  feasibility checks) is materially higher.

**When to revisit:** If a reviewer specifically objects that
"single-axis or double-axis matching can't prove your locality
hypothesis, you need to match all three scalar moments simultaneously,"
M1 is the response. Otherwise the cost-benefit doesn't favor it for the
primary paper.

**Implementation sketch:** At each t, solve the 3-eq system (rate,
displacement, information) for 3 free parameters of the mixture (any
choice — e.g., p₀, p₁ with σ_narrow, σ_wide fixed, then derive p₂ =
1 - p₀ - p₁). Precompute a lookup over t. Feasibility region may exclude
extreme t (very small or very large) where the matching constraints
can't all be satisfied with valid probabilities.
