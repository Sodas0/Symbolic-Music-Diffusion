# Gaussian corruption — options for matching Uniform's loss floor

Context: `DiscreteGaussianCorruption` (corruptors.py:156) perturbs *every* valid
position with rounded Gaussian noise, with σ ~ U(0, category_width). On
average that leaves <1% of positions exactly clean (vs ~50% for
`UniformCorruption`), so the achievable CE floor is much higher and the
reported train loss looks worse even at a comparable difficulty.

Options below are roughly ordered cheapest → most invasive.

---

## 1. Bernoulli-gate the Gaussian (your idea)

Sample a per-(sample, category) corruption fraction `p` like Uniform does,
then for each valid position independently:
- with prob `(1 − p)` → leave unchanged
- with prob `p` → add rounded Gaussian noise

Sub-variants:
- **(a)** Same σ for all selected positions in a (sample, category) bucket —
  one std per bucket, applied only where the Bernoulli fired.
- **(b)** Independent σ per selected position — draw σ fresh per position
  from some distribution.

Pros: makes Gaussian structurally analogous to Uniform; `t_val` can be the
Bernoulli rate so its meaning matches across corruptors; the (1−p) fraction
of positions are *exactly* clean, restoring the same "free" CE floor that
Uniform enjoys.
Cons: two coupled hyperparameters (p and σ) — what schedule do you sample
σ from once Bernoulli decoupling is in? Variant (b) probably isn't worth
the extra randomness over (a); the model sees per-position behavior anyway.

---

## 2. Skew σ toward small values (your idea)

Keep the dense (every-position) noise, but sample σ from a distribution that
puts more mass near 0 so that the *expected* fraction of round-to-zero
positions is ~50% on average — matching Uniform.

Concrete shapes worth trying:
- σ = `cat_width * U(0,1)**k` for some k > 1 (k=2 or k=3 puts heavy mass
  near 0).
- σ ~ LogUniform(σ_min, σ_max).
- σ ~ HalfNormal(scale chosen so E[P(round=0)] ≈ 0.5).

Pros: minimal code change; preserves the "noise everywhere, locally
correlated" property that's the conceptual reason to pick Gaussian over
Uniform in the first place.
Cons: σ still isn't directly interpretable as a corruption rate the way
Uniform's `corruption_amounts` is — the model's `t_val` conditioning is
still less informative. Also, the right exponent/shape is empirical;
you'd have to verify the resulting clean-fraction matches Uniform.

---

## 3. Parameterize σ by a target change-fraction (cleaner version of #2)

Pick the *t* that gets passed to the model first: sample `τ ~ U(0, 1)` per
(sample, category), then solve for the σ that makes `E[P(round(N(0,σ²))≠0)] = τ`.
Closed form (continuous approx):

  τ ≈ erf(0.5 / (σ√2))  ⇒  σ ≈ 0.5 / (√2 · erf⁻¹(1 − τ))

Pros: `t_val = τ` is now directly comparable to Uniform's `t_val` (both are
"expected fraction of positions changed"); same per-category sparsity
distribution as Uniform; preserves Gaussian's local-shift character on the
changed positions. This is probably the most principled of the σ-side fixes.
Cons: slightly more math in the corruptor; need to clamp τ away from {0,1}
to keep σ finite.

---

## 4. Score only the actually-changed positions (loss-side fix)

Don't touch the corruptor at all — instead build a `prediction_mask` in the
corruptor where `corrupt_ids != input_ids` and route it through the
existing `pred_mask` plumbing (the masking corruptor already does this; see
dataloader.py:70 and train.py:208–210).

Pros: zero algorithmic change to how Gaussian corrupts — just makes the
loss number directly comparable to MaskingCorruption's. Reveals whether
the underlying denoising difficulty is actually different or whether the
loss-floor gap is the whole story.
Cons: changes what loss *means* — model still learns "copy at unchanged
positions" for free at inference, since it isn't told `pred_mask` then.
Could also be combined with any of #1–#3 above. Probably best as a
diagnostic (verify the theory) rather than a permanent fix.

---

## 5. Cap σ well below category_width

Simplest possible knob: σ ~ U(0, k · cat_width) with k ∈ {0.1, 0.25}.
Equivalent to "Gaussian, but never enormously corrupted."

Pros: one-line change. Useful as a quick sanity check before committing
to #2 or #3.
Cons: throws away the high-noise regime of the schedule entirely; the
model never trains on the "most of the sequence is garbage" cases, which
hurts iterative denoising during inference if you ever sample from high σ.

---

## Recommendation

If the goal is "make Gaussian's reported loss comparable to Uniform's
without changing what we're actually doing," **#4** is the cleanest first
step — it confirms the theory and costs nothing structurally.

If the goal is "make Gaussian a genuinely better-behaved noise model that
the team can train and evaluate on equal footing," **#3** (or the
combination of #1 + #3) is probably worth the time — it gives a meaningful
`t_val`, matches sparsity to Uniform, and preserves the locality that
motivated picking Gaussian in the first place.

**#5** is worth doing first as a fast diagnostic regardless — it's a
one-line experiment that tells you how much of the gap is "σ too large"
vs "every-position noise is the problem."
