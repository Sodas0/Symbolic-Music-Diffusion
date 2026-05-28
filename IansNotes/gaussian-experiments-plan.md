# Gaussian Corruption Experimental Plan

This document specifies the experiments for the planned publication
comparing discretized-Gaussian corruption to Masking and Uniform
corruption for discrete diffusion on symbolic music. The full catalog
of considered Gaussian variants — with derivations, implementation
notes, and fairness-axis analysis — lives in
`gaussian-corruption-options.md`. This doc commits to a specific
subset for primary experiments and records the rationale for inclusion
or exclusion of each candidate.

---

## The 5-method primary comparison

| Method | Family | Role |
|---|---|---|
| Masking | (existing) | Baseline 1 |
| Uniform | (existing) | Baseline 2 |
| D1: τ-uniform `solve_std` | Dense Gaussian | Naive Gaussian baseline |
| D2: MI-matched (mask-matched by default; uniform-matched optional) | Dense Gaussian | Principled dense Gaussian |
| S1: Bernoulli-gated rate ∩ information | Sparse Gaussian | Principled sparse Gaussian |

### Why each method is included

**Masking corruption** — established baseline; the corruption process
used by MDLM (the framework this project extends). Includes the
absorbing-state structure (the [MASK] token explicitly flags corrupted
positions) that has been empirically dominant in discrete diffusion
across multiple recent works.

**Uniform corruption** — established baseline; the canonical
non-absorbing discrete-diffusion forward process. Provides a comparison
point where corrupted positions are replaced with uniformly-random
tokens from the vocabulary (no ordinal structure exploited). The
rate/displacement/t-dist fairness analyses throughout
`gaussian-corruption-options.md` use Uniform as the reference (Mask
shares the rate axis but has trivially-zero displacement); the
information-axis analyses use Mask's H-curve (`t · log(N)`, exact) as
the canonical reference, with Uniform's curve (`H₂(t) + t · log(N)`)
available as an alternative target.

**D1 — τ-uniform `solve_std` (naive Gaussian baseline)** — the natural
MDLM-analog of replacing the [MASK] token with discretized Gaussian
noise. At time t, σ is chosen via `solve_std(τ)` so that
E[fraction changed] = τ, preserving MDLM's "t = corruption rate"
semantics. This is the obvious first thing to try when extending MDLM
to Gaussian noise; a reviewer evaluating "MDLM extended to Gaussian"
would write D1 as their first guess. We include it specifically because
its H-curve undershoots both reference H-curves (mask and uniform — see
note below) in the middle of t (at τ = 0.5, H ≈ 1.12 vs Mask's 2.43 nats
for N = 128; Uniform is 3.12 nats), exposing the failure mode that
motivates the principled variants.

**D2 — MI-matched (principled dense Gaussian)** — `σ = N^t / √(2πe)`
(mask-matched, the default), chosen so that `H(X | X̃) ≈ t · log(N)`
matches the masking-kernel H-curve from D3PM (Austin et al. 2021,
Appendix A.7). Configurable to match the uniform-kernel curve instead
via `match="uniform"`, which uses `σ = exp(H₂(t)) · N^t / √(2πe)` and
targets `H₂(t) + t · log(N)`; the two formulas differ by ≤ log(2) ≈
0.693 nats at the midpoint. Dense formulation: noise is applied at
every valid position, no Bernoulli gate. Has direct lineage to D3PM
§4.2's discretized-Gaussian transition kernel — defensible as "the
standard Gaussian transition kernel, with the schedule chosen by an
information-theoretic criterion rather than ad hoc." Fixes D1's
H-curve undershoot while staying in the canonical dense-Gaussian
formulation.

**S1 — Bernoulli-gated rate ∩ information (principled sparse Gaussian)** —
constant σ ≈ 0.241·N with f = t. Matches Mask on both rate and
information by construction (`H = t · log(N)`). Sparse formulation:
un-gated positions are *exactly clean*, structurally analogous to how
Masking and Uniform leave un-corrupted positions untouched. Tests
whether the locality benefit survives when the Gaussian variant is
given the same "exactly-clean un-gated positions" structural property
as the baselines.

> **Note on reference H-curves.** The two existing baselines have
> *different* H(X | X̃)(t) curves, by an H₂(t) gap:
> - **Mask** (absorbing): `H(X | X̃) = t · log(N)`, exact under any data prior.
> - **Uniform** (replacement): `H(X | X̃) ≈ H₂(t) + t · log(N)`, large-N under
>   uniform data prior.
>
> Mask is used as the canonical reference for the H-curve matching arguments
> in this plan (cleaner derivation, exact formula). D2 is configurable to
> match either curve so we can report robustness to the choice of reference
> in an ablation if reviewers ask. The full discussion is in
> `gaussian-corruption-options.md`.

### Narrative arc the comparison enables

1. **Hypothesis**: Gaussian-shaped noise on ordinal token vocabularies
   (pitch, velocity, duration, time-shift) should outperform Uniform
   replacement because the denoising task can exploit ordinal locality.
2. **Naive extension** (D1) shares MDLM's "t = rate" semantics but
   under-shoots the reference H-curve (whether mask or uniform).
3. **Principled fixes** (D2, S1) match the reference H-curve via
   different constructions: D2 by tuning dense σ to match information
   destruction (default target: mask's `t · log(N)`); S1 by gating +
   tuning σ to match rate and information simultaneously.
4. **Expected result**: D2 and S1 both outperform Masking, Uniform, and
   D1. The locality property is doing the work; the win is robust
   across the dense/sparse structural choice.
5. **Falsifiable predictions**: if D2 and S1 don't both beat the
   baselines, the locality hypothesis is weaker than claimed. If only
   one wins, the dense/sparse choice matters more than expected and
   becomes a research finding in its own right.

---

## Other methods considered

The Gaussian-corruption design space has 11 catalogued variants beyond
Masking and Uniform; we are running 3. The remaining 8 are documented
here with the rationale for why they were excluded from primary
experiments. Split into "good follow-up" (worth running if specific
reviewer objections arise or if the primary results suggest a more
detailed lens) and "probably ignore" (subsumed by the primary methods,
or otherwise not adding load-bearing information).

### Good follow-up candidates

These are methods worth running if the primary results suggest the
question they're designed to answer is worth digging into, or if a
specific reviewer objection demands them.

#### D3 — E[|delta|]-matched Gaussian

- **What could be gained**: a displacement-axis fairness lens. D3
  matches Uniform's expected token displacement at each t (`σ = t · N / 2.39`),
  the third scalar fairness axis (alongside D2's information match
  and D1's rate match). Running it would let us claim "Gaussian wins
  on rate-matched, displacement-matched, *and* information-matched
  comparisons" — full fairness triangulation across all three scalar
  axes.
- **Why not primary**: D3's H-curve over-shoots Uniform's in the middle
  of t (σ linear in t saturates information destruction quickly). Not
  H-curve matched, so generation behavior may differ from Uniform's in
  ways that confound the displacement-fairness signal. Also, D3's
  conditioning semantics drift (t means "displacement budget" rather
  than "fraction changed"), breaking the unified t-axis story across
  methods. Best deployed as a supplementary fairness figure if
  reviewers ask "is your win robust on the displacement axis?" rather
  than as a primary comparison.

#### D5 — ELBO-derived σ schedule

- **What could be gained**: a noise schedule derived from first
  principles (the variational lower bound for the discretized-Gaussian
  forward process), rather than chosen heuristically or for fairness
  matching. Would let us claim the schedule itself is *theoretically
  optimal* for the forward process, not an empirical or fairness-engineered
  choice. Aligns with the recent literature on entropic time
  schedulers (Stančević et al. 2025) and information-guided noise
  allocation (Hang et al. 2024).
- **Why not primary**: materially more work — requires deriving the
  per-timestep KL terms for the discretized-Gaussian kernel on this
  categorical-with-ordinal state space. For variant (b) of D5, also
  requires joint optimization of the schedule with the denoiser.
  Likely a separate paper rather than an additional method in this
  paper. The current paper's contribution can stand on H-curve match
  to a baseline without needing the ELBO derivation.

#### S5 — Bernoulli-gated rate ∩ displacement

- **What could be gained**: a sparse double-axis match on rate and
  displacement (constant σ ≈ 0.418·N, f = t). Tests the same
  "matched-displacement Gaussian still wins" hypothesis as D3, but in
  the sparse family — relevant if S1's rate ∩ information match wins
  but we want to verify the sparse advantage isn't specific to the
  information-axis match.
- **Why not primary**: S5's H-curve is "close" to Uniform's (slope
  ratio 1.11) but not exact, where S1's is exact. S1 dominates S5 on
  the H-curve match axis. Information match is also more theoretically
  defensible than displacement match — H(X | X̃) is the most
  fundamental "what does the channel destroy" quantity. Best deployed
  as supplementary if a reviewer specifically asks "does the win
  survive when matching displacement instead of information in the
  sparse family?"

#### S6 — Bernoulli-gated displacement ∩ information

- **What could be gained**: a double-axis match that drops the rate
  match. Useful for arguing "the rate match in S1 isn't load-bearing —
  even when rate is allowed to drift, matching the two
  channel-destruction moments (displacement and information) still
  beats Uniform." Niche but defensible.
- **Why not primary**: requires a precomputed (σ(t), f(t)) lookup
  table (no constant-σ solution) and the most-cited fairness axis (rate)
  is unmatched. Hard to motivate without a specific objection in mind.
  The strongest reason to run it is a hypothetical reviewer who says
  "all your sparse variants match rate — show me what happens when you
  don't" — and that's a niche objection.

### Probably ignore

These are methods that are either subsumed by the primary set
(redundant — running them adds noise to the comparison without new
information) or that fall outside the paper's scope.

#### D4 — σ-distribution + τ-derived t_val

- **What could be gained**: in principle, training on a broader
  distribution of σ values than D1, addressing D1's σ-concentration
  issue. Some specific choices of σ-distribution (LogUniform,
  power-law) could give a wider noise-magnitude spectrum at training
  time.
- **Why ignore**: D4 conditions on `τ_effective`, whose distribution is
  *not* uniform (it's determined by the chosen σ-distribution). This
  is a ✗ on the t-distribution fairness axis, meaning the model sees a
  non-uniform t-conditioning at training while Uniform / Masking /
  D1 / D2 / S1 all condition on τ ~ U(0, 1). Including D4 in the
  comparison introduces a confound that makes its results not directly
  comparable to the others. D1 is strictly better as the "naive
  baseline" role.

#### S2 — Bernoulli-gated, t = displacement

- **What could be gained**: a sparse single-axis displacement match,
  with the (σ, f) joint as the free parameter. The displacement-match
  curve in (σ, f)-space provides various decompositions ("few large
  jumps" vs "many small jumps") at fixed displacement budget.
- **Why ignore**: subsumed by S5 (which adds a rate match on top of
  displacement match) or S6 (which adds an information match). If
  displacement is the axis of interest, S5 or S6 gives the same
  displacement match plus an additional constraint. There's no
  scenario where S2 wins specifically over S5 or S6 unless one
  particular (σ, f) decomposition has properties the double-matched
  variants don't — and that's a niche enough finding that it doesn't
  belong in primary experiments.

#### S3 — Bernoulli-gated, t = information

- **What could be gained**: a sparse single-axis information match.
  Matches Uniform's H-curve exactly (by construction), with the
  (σ, f) joint as the free parameter.
- **Why ignore**: subsumed by either D2 (dense info-match — same H
  curve, simpler structure, no compound process) or S1 (sparse
  info-match + rate-match — same H curve, plus rate-axis fairness).
  No comparison scenario favors S3 over both D2 and S1.

#### S4 — Bernoulli-gated, τ = rate

- **What could be gained**: a sparse method that matches only rate
  (with σ schedule independent). If σ is chosen as a constant equal to
  N/√(2πe), S4 reduces to S1 exactly. With any other σ choice, S4 is a
  sparse rate-matched variant.
- **Why ignore**: subsumed by S1. The case where S4's σ ≈ 0.241·N
  constant matches D2 / S1's σ is *literally S1*. The case where σ is
  something else introduces an extra hyperparameter (the σ schedule)
  without a clear comparison-driven reason. S1 covers the
  rate-matched-sparse-Gaussian role with a principled σ choice.

#### M1 — 3-component mixture

- **What could be gained**: in principle, a noise channel that matches
  Uniform on *all* three scalar fairness axes simultaneously (rate,
  displacement, information). The strongest possible fairness claim
  achievable by any non-Uniform corruption process — "we match every
  scalar moment of Uniform's channel and still win."
- **Why ignore (for primary)**: M1 leaves the Gaussian noise family
  entirely (it's a mixture of clean + Gaussian + uniform components).
  Reviewers would reasonably ask "why this specific mixture and not
  another?" — and there's no canonical answer. Triple-matching also
  introduces 3+ free parameters in the noise spec, each requiring
  tuning and justification. The marginal value over S1 / D2 (which
  already match information, the most fundamental scalar) is limited:
  matching all three scalar moments doesn't make the channel
  equivalent to Uniform anyway, because the intrinsic locality /
  posterior-shape axes still differ. Pay the modeling complexity for
  diminishing returns. Could be revisited as a deliberate research
  follow-up if a reviewer specifically demands "match every scalar
  axis simultaneously" — but that objection is unlikely given that
  S1 already matches two of three exactly.
