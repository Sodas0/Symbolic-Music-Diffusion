# Metric Recommendations

Additions to the evaluation suite for the "repair beginner piano performances" model.

**Context / constraint.** No real beginner ground-truth data exists, and there's no
prior work to borrow a protocol from. So *all* current evaluation is on one axis:
corrupt a clean clip → repair → compare to the clean original. The central risk is
**circularity** — the model may just be learning to invert its own corruptor rather
than learning what clean playing looks like. The additions below are chosen mainly to
break that circularity and to add real-data / distributional evidence.

**Already have:** paired reconstruction fidelity (semantic distance, exact accuracy,
ins/del, timing net, Δ-improvement, confusion matrices) in `test.py`; per-category EMD
on token marginals + diversity/coverage in `EMD_compare.py`; difflib note-alignment
(aligned/missing/spurious rates) in `test_with_resample.py`.

---

## 1. Corruption-blind plausibility model (perplexity)  — *highest value*

Train a small **autoregressive** LM on **clean data only** (train+val + existing
augmentations is fine for a verifier). Report its **true perplexity** on
corrupted / repaired / clean-test sequences.

**Why:** The scorer never sees the corruptor, so "repaired is more plausible than
corrupted" is evidence that is *not circular* with the corruption process — the one
independent "this looks like real playing" signal available without real test data.
Use a proper AR LM → true perplexity (one forward pass, a proper likelihood, one
sentence to defend). ELBO-from-MDLM (a bound) or masked pseudo-perplexity (N passes,
a proxy) are fallbacks only if reusing existing infra matters more than a clean number.

**Always report alongside diversity/coverage** (already in `EMD_compare.py`) — perplexity
alone rewards over-smoothing toward the mean.

## 2. Cross-corruption generalization  — *protocol, not new code*

Train on one corruption process, evaluate with a **different** one: `MistakeSim`→`Gaussian`,
held-out mistake types, or corruption strengths outside the training range. Reuses all
existing `test.py` metrics unchanged.

**Why:** Direct test of "learned clean music" vs "learned to invert this corruptor." If
repair quality holds off-distribution, that's the strongest available stand-in for the
external validity you can't measure directly (no real test set).

## 3. Identity / over-correction test on clean input  — *real data, zero annotation*

Feed **uncorrupted performances** and measure how much the model edits them (edit magnitude /
fraction of notes changed). A good repair model should leave already-good playing nearly
untouched; heavy rewriting = over-correction. Runs on real data with no ground truth, directly
probing the "improve without harming" half of the thesis.

**Which `t` to pass matters — it changes what you measure.** `t_vals` is the conditioning that
tells the model *"assume this input is corrupted this much"* (`model.py:479-498`), so it's a
repair-strength knob, not a fact about the input:

- **`t = 0` (honest, "input is clean"):** near-identity by construction (at `t=0` the training
  target equals the input). Run it once as a **boundary sanity check** — if the model still edits
  clean input here, the `t=0` behavior is miscalibrated — but it's weak evidence on its own.
- **`t > 0` (deployment operating point): the real test.** In deployment there is no true `t` —
  on a real performance you *pick* one, and the model "repairs" as if the input were corrupted at
  that level. Passing `t>0` on already-clean input makes the model hallucinate corruption to fix
  and damage good notes. Edit magnitude here = the over-correction cost at that operating point.

**Run it as a sweep, not a single `t`.** Plot **edit-magnitude-on-clean-input vs `t`** (the
over-correction curve) and overlay it on the existing corrupted-input recovery curve (fidelity vs
`t`). The deployment sweet spot is where recovery is high but clean-input damage is still low —
this overlay is how you justify choosing a deployment `t` without a true one, and makes a useful
figure. Because conditioning is **per-dimension** (10 dims in V2), sweep each axis independently
(e.g. raise only the assumed insertion rate → count real notes deleted) for a per-knob
hallucination-risk profile.

## 4. MGEval-style musical feature distributions

Beyond the raw token marginal, compute distributions over derived musical features —
pitch-interval histogram, inter-onset-interval (IOI) / note density, pitch-class
transition matrix, polyphony — and measure each feature-distribution's distance to the
clean set (reuse the existing Wasserstein/EMD plumbing). Show **repaired closer than
corrupted**.

**Why:** Field-standard realism metric (Yang & Lerch 2020) that captures higher-order
structure token marginals miss. Defensible protocol for a first-of-its-kind paper.

**Tooling:** see *Tools & references* below — MGEval for the feature formulas, MusPy for the
#6 rates, existing EMD for the comparison.

## 5. Substitution-side over-correction rate  — *cheap; data already in `evaluate()`*

On corrupted-then-repaired clips, report the rate at which the model **rewrites notes that
were already correct** (pitch/velocity/duration/timing), split from the fix rate on notes
that were actually corrupted.

**Why:** The one piece of "collateral damage" the current headline Δ nets away invisibly.
`test.py` already accumulates everything needed. (Insertion/deletion collateral is partly
covered by the existing FP-NUL and spurious-note rates.)

## 6. Music-theoretic error rates

Directly measure musical error types: out-of-key / out-of-scale note rate (vs estimated
local key) and beat/tempo-grid timing deviation. Show corrupted→repaired reduces each.

**Why:** Interpretable, human-meaningful "error" axes that map onto the beginner-mistake
framing, rather than only aggregate token statistics.

## 7. Realized-sequence edit distance / alignment  — *end-to-end; NOT for the in-place grid*

On the **realized** output (edits actually applied — NUL-flagged notes removed and survivors
shifted, as `clean_insertions` does), report edit distance to the clean reference:
**Levenshtein(corrupted_realized, clean) vs Levenshtein(repaired_realized, clean)** — repair
should reduce it. Weight substitutions by musical distance; optionally use **Damerau**
(adjacent transposition as one edit) for wrong-order note errors.

**Scope — important.** This adds nothing on the fixed 256×4 grid. There, insertions/deletions
are represented *in place* (NUL markers, no shifting), so `corrupt_ids`, `x0`, and the
prediction all correspond position-for-position; Levenshtein has no misalignment to exploit and
collapses to the Hamming-style disagreement count `test.py` already reports. It only differs
once edits are **realized** into a variable-length sequence — the resample/deployment path,
which is exactly where the code already falls back to `difflib`.

**Why (not redundant there):** the in-place metrics score each slot *given the true alignment*
(a per-slot diagnostic); the realized-sequence distance scores the output *as a sequence someone
hears*, where alignment errors **compound** (one wrongly-kept insertion shifts every later note).
That's the end-to-end view the in-place metric deliberately factors out — added external validity
for a paper about an actually-heard improved performance.

**Upgrade over `difflib`:** replace the resample evaluator's `difflib` alignment with
**Needleman–Wunsch** (Biopython `PairwiseAligner`) using a musical substitution matrix — ideally
**derived from the confusion matrices `test.py` already computes** — plus **affine gap penalties**
(a contiguous dropped phrase costs less than scattered drops). Gives percent-identity, indel
counts, and a semantic-distance-aware alignment score in one, all note-count-aware.

---

## Not recommended / deferred

- **BLEU** — reference-based n-gram precision; symbol-blind (a 1-semitone miss scores as a
  total miss), so strictly worse than the semantic distance already computed. Skip.
- **Fréchet / embedding distance** — no pretrained symbolic-music encoder on hand; not worth
  the infra now.

## Supporting notes

- **Internal baselines** (no prior work to compare against): identity (do nothing),
  quantize-to-grid + snap-to-key heuristic, plain denoising autoencoder. The metrics above
  must beat these — "beats identity + a rule-based fixer" is a stronger claim than fidelity
  numbers alone.
- **Small self-made real set:** scope it as a *perceptual validation* set (not a benchmark) —
  a few real beginner clips, a pianist rates repaired vs input, report **correlation** with
  the automatic metrics. Plugs into the existing `manual_eval` GUI and turns small size into
  the standard "our proxies track human perception" argument.
- **Guardrail:** validate every reference-free metric (perplexity, MGEval, error-rates) on the
  paired axis first — confirm it orders clean > repaired > corrupted on held-out corrupted
  clips — before trusting it as a standalone judge.

---

## Tools & references

- **MGEval** — feature extractors + the intra-set/inter-set distribution-comparison methodology
  (the basis for #4). Reference implementation is clone-from-source, MIDI-based, with Python-2-era
  deps — expect install friction.
  - Repo: <https://github.com/RichardYang40148/mgeval>
  - Paper: L.-C. Yang & A. Lerch, "On the evaluation of generative models in music," *Neural
    Computing and Applications* 32:4773–4784, 2020. <https://doi.org/10.1007/s00521-018-3849-7>

- **MusPy** — maintained, `pip install muspy`; its `muspy.metrics` (`scale_consistency`,
  `pitch_in_scale_rate`, `groove_consistency`, `pitch_class_entropy`, `polyphony`, …) cover most
  of #6. Mostly scalar per-piece features, so for #4 you'd compare distributions of those scalars
  yourself.
  - Repo: <https://github.com/salu133445/muspy> · Docs: <https://salu133445.github.io/muspy/>
  - Paper: H.-W. Dong, K. Chen, J. McAuley & T. Berg-Kirkpatrick, "MusPy: A Toolkit for Symbolic
    Music Generation," *ISMIR* 2020. <https://arxiv.org/abs/2008.01951>

- **Sequence alignment / edit distance (for #7)** — bioinformatics tooling for the realized-output
  metric. `pip install`-able; none currently in the env.
  - Global/local alignment with custom substitution matrix + affine gaps: Biopython
    `Bio.Align.PairwiseAligner` (<https://biopython.org/>); faster: `parasail`, `scikit-bio`.
  - Weighted edit distance: `weighted-levenshtein`, `rapidfuzz`, or `editdistance`.

**Pragmatic path for this repo:** lift the ~5 MGEval feature extractors onto the token
representation and reuse the existing EMD (avoids the MIDI round-trip and mgeval's deps); add
MusPy only for the #6 key/scale/beat rates.
