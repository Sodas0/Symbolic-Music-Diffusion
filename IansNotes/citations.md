# Citations

Key papers for the Gaussian corruption / entropy-based schedule design work. Each entry includes a 1–2 sentence summary of what we use it for.

## Synthesis: why current cross-kernel comparison standards are inadequate, and why entropy matching fixes them

The argument this reference list supports, stated end-to-end. Each numbered claim is backed by citations listed in the sections that follow.

**1. The continuous-diffusion community already recognized that comparing forward processes at matched `t` is misleading, and switched to comparing at matched information content instead.** Dieleman 2024 ([sander.ai](https://sander.ai/2024/06/14/noise-schedules.html)) is explicit: log-SNR is "a direct measure of the amount of information obscured by noise, and is therefore easier to compare across different settings: different models, different noise schedules, but also across VP, VE and sub-VP formulations." VDM (Kingma et al. 2021, [arxiv 2107.00630](https://arxiv.org/abs/2107.00630)) proves that the continuous-time VLB is invariant to the noise schedule given fixed log-SNR endpoints, which is the theorem that *licenses* log-SNR matching as the proper cross-method comparison axis on the continuous side. Singhal et al. 2025 ([arxiv 2502.08598](https://arxiv.org/abs/2502.08598)) goes further by disentangling total variance from SNR so that VP and VE can be put on the same axis independently of their variance evolution. So in continuous diffusion, the field has converged on: "do not compare at matched `t`; compare at matched information content." Schedules used during training are no longer claimed to be commensurable on a `t` axis (Hoogeboom et al. 2023, [arxiv 2301.11093](https://arxiv.org/abs/2301.11093); EDM, Karras et al. 2022, [arxiv 2206.00364](https://arxiv.org/abs/2206.00364)).

**2. The information-content axis is mathematically well-defined for discrete diffusion too.** Latent Shadows ([arxiv 2602.00792](https://arxiv.org/abs/2602.00792)) proves Gaussian-discrete duality: taking the argmax of a Gaussian latent at any diffusion step produces a categorical distribution identical to that of a uniform-state discrete diffusion. This means discrete and continuous forward processes are not just analogous, they are *the same process up to projection* — so an information-content axis spans both. Information-Theoretic Discrete Diffusion (Jeon et al., NeurIPS 2025, [arxiv 2510.24088](https://arxiv.org/abs/2510.24088)) ports the I-MMSE identity to the discrete setting via the I-MDSE and I-MDCE relations, linking discrete-diffusion losses directly to mutual information with the same rigor I-MMSE provides for continuous diffusion. Information-Theoretic Diffusion (Kong & Cui, ICLR 2023, [arxiv 2302.03792](https://arxiv.org/abs/2302.03792)) and MMG ([arxiv 2509.20609](https://arxiv.org/abs/2509.20609)) provide complementary machinery. D3PM Appendix A.7 ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006)) shows the same idea applies at the per-position level for discrete kernels via the marginal-entropy formulation. The framework is in place.

**3. Despite this, every existing discrete-diffusion cross-kernel comparison we located uses a substantially weaker fairness standard than the continuous side's matched-log-SNR practice.** The prevailing convention is **same architecture + same training compute + same evaluation metric, with each kernel free to use its own best-found noise schedule**. Concretely:

  - **D3PM (Austin et al. 2021)**, the foundational cross-kernel benchmark, uses linear-in-t for D3PM-Gauss, cosine for D3PM-uniform, and MI-linear for absorbing/nearest-neighbor. So the headline result "absorbing 76.9 vs uniform 137.9 perplexity on LM1B" is at matched architecture but *unmatched* per-position H — uniform and absorbing are destroying different amounts of information at the same `t`.
  - **SEDD (Lou et al., ICML 2024, [arxiv 2310.16834](https://arxiv.org/abs/2310.16834))** compares uniform vs absorbing under score entropy at same architecture and training but uses different per-kernel sampling strategies (note their own observation that "analytic generally outperforms Euler sampling, and this is a major factor for the uniform model" — kernel performance is sensitive to choices that are not held constant).
  - **MD4 (Shi et al., NeurIPS 2024, [arxiv 2406.04329](https://arxiv.org/abs/2406.04329))** compares masked diffusion against D3PM-Gauss and Campbell et al. by holding architecture and compute fixed, with each baseline keeping its original schedule.
  - **MDM-Prime (Chao et al. 2025, [arxiv 2505.18495](https://arxiv.org/abs/2505.18495))** is explicit about the operative standard: *"preserving the overall architectural design enables a fair comparison with the baseline."* Architecture matching is treated as the operative fairness criterion.
  - **Unified Discrete Diffusion (Zhao, Ding et al. 2024, [arxiv 2402.03701](https://arxiv.org/abs/2402.03701))** unifies discrete-time and continuous-time formulations of the *same* kernel; it does not address the kernel-family comparison problem.

**4. The consequence is a structural confound in published cross-kernel results.** Comparing kernels at matched architecture but unmatched per-position H mixes two distinct effects: (i) how much information each kernel destroys at each step, and (ii) the structural properties of each kernel's posterior — locality, identifiability, the shape of `p(x_0 | x_t)`. The first is a schedule artifact; the second is the actual property of interest when asking "which kernel is intrinsically better suited to this modality." Without matched-H, published rankings cannot disentangle these. This is the same problem the continuous-diffusion field solved by switching from `t` to log-SNR — and the same fix applies.

**5. Per-position H is the natural discrete analog of log-SNR, with formal precedent and a recognized approximation cost.** D3PM A.7 established per-position marginal entropy as the design surrogate in discrete diffusion. Stančević et al. 2025 ([arxiv 2504.13612](https://arxiv.org/abs/2504.13612)) defines entropic time `T_t = H[x_0] − H[x_0 | x_t] = I[x_0; x_t]` and argues for equal-information-per-timestep schedules, generalizing log-SNR matching to an entropy framework. InfoNoise (Raya et al. 2026, [arxiv 2602.18647](https://arxiv.org/abs/2602.18647)) and Ambrogioni 2025 ([arxiv 2508.19897](https://arxiv.org/abs/2508.19897)) reinforce conditional-entropy-rate as the right design and analysis quantity. The well-known gap between per-position H and joint sequence H is formally characterized by DUS (Luxembourg et al. 2025, [arxiv 2506.19037](https://arxiv.org/abs/2506.19037)) and Lavenant & Zanella 2025 ([arxiv 2510.25544](https://arxiv.org/abs/2510.25544)) — the cross-position information that per-position matching does not equalize is a quantifiable residual (conditional total correlation), not a hidden flaw.

**6. Adjacent work uses entropy/information quantities to control or design a single forward process, but stops short of using them as a cross-process comparison control.** Constant Rate Scheduling ([arxiv 2411.12188](https://arxiv.org/abs/2411.12188)) enforces a constant distributional-change rate within a single process. Entropy-Controlled Flow Matching ([arxiv 2602.22265](https://arxiv.org/abs/2602.22265)) enforces a global entropy-rate budget on a single forward process. Soft Diffusion (Daras et al. 2022, [arxiv 2209.05442](https://arxiv.org/abs/2209.05442)) unifies score matching across general linear corruptions but its axis is the corruption operator's spectrum, not entropy. The within-process use of these quantities is now standard; extending the same logic to *between-process* comparison is the small but load-bearing step prior work has not taken.

**7. Synthesis.** Continuous diffusion uses log-SNR as its cross-method comparison axis because comparing at `t` is known to confound information loss with kernel structure. The mathematical machinery to do the same in discrete diffusion exists (D3PM A.7 entropy schedules; I-MDSE/I-MDCE; the Latent Shadows duality) — but no published discrete-diffusion cross-kernel comparison uses it. The prevailing standard (same architecture + same compute + per-kernel-best schedule) is structurally weaker than the matched-log-SNR standard already established in the continuous case. Our matched-per-position-H protocol is the discrete-diffusion analog of the continuous side's matched-log-SNR practice. It does not introduce a new comparison axis to the field; it imports an axis the field already uses, into a setting that should have been using it all along.

**Caveat:** per-position H is not joint sequence-level H. The gap is the conditional total correlation, formally characterized in DUS and Lavenant–Zanella, and shows up as method-specific cross-position info leakage in our protocol's empirical entropy gap (optional Steps 5–7 in `entropy-comparison-methodology.md`). This is a known approximation, not an unaccounted-for flaw, and the matched-H protocol remains strictly more rigorous than the prevailing standard regardless.

## Discrete diffusion: entropy-based schedule design (per-position)

**D3PM — Austin et al. 2021** ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006))
Canonical discrete diffusion paper. Appendix A.7 derives the
mutual-information-based noise schedule using **per-token marginal entropy** with empirical token frequencies. Direct precedent for our per-position framing and the source of the `H(X | X̃) = t · log(N)` formula for masking and the marginals from which we derive the uniform-kernel analog `H₂(t) + t · log(N)`. D2's σ formula is set so the Gaussian channel's differential entropy matches this curve.

## Discrete diffusion: per-position vs sequence-level entropy (the "entropy gap")

**DUS — Luxembourg et al. 2025** ([arxiv 2506.19037](https://arxiv.org/abs/2506.19037))
Formalizes the **entropy gap** `Δ(I_t; S_t) := Σ H(X_i | S_t) − H(X_{I_t} | S_t)` between per-position-sum and joint conditional entropy in masked discrete diffusion. Frames the per-position sum as a "tractable surrogate for the intractable joint" with the gap quantifying the approximation error. Caveat: their setting is *reverse/sampling-time parallel unmasking*, not forward-schedule design — but the mathematical machinery is the same. We cite for the entropy-gap terminology and the formal acknowledgment that per-position H is a known approximation to joint H in discrete diffusion.

**Lavenant & Zanella 2025** ([arxiv 2510.25544](https://arxiv.org/abs/2510.25544))
Defines a sequence-level "information profile" and an explicit
**conditional total correlation** term measuring the gap between joint and product-of-marginals: `TC_π(z_k | x_{z<k}) = KL(π(x_{z_k}|x_{z<k}) ‖ ⊗_i π(x_i|x_{z<k}))`. Their optimal sampling schedules depend on this joint quantity. Same caveat as DUS: sampling-time factorization of the learned denoiser, not forward kernel design. We cite as evidence that sequence-level entropy analysis for discrete diffusion
is an established (recent) framework and that the joint-vs-marginal gap is quantified by total correlation.

## Continuous diffusion entropy / schedule design (sample-level)

**Stančević et al. 2025 — Entropic Time Schedulers** ([arxiv 2504.13612](https://arxiv.org/abs/2504.13612))
Defines entropic time `T_t = H[x_0] − H[x_0 | x_t] = I[x_0; x_t]` for
continuous diffusion and argues for equal-information-per-timestep schedules. Sample-level differential entropy framework (x_0 is the full image vector). We cite as the conceptual precedent for using conditional entropy as a schedule design target — equivalent motivation to our H-curve matching, with sample-level rather than per-position framing.

**InfoNoise — Raya et al. 2026** ([arxiv 2602.18647](https://arxiv.org/abs/2602.18647))
Continuous-domain framework using sample-level conditional entropy rate `dH[x_0 | x_σ]/dσ` via the I-MMSE identity to reallocate training compute across noise levels. Training-time analog of Stančević's inference-time framework. We cite as a recent example of entropy-curve-based schedule design and as evidence that this style of analysis is active research.

**Ambrogioni 2025 — Information Dynamics of Generative Diffusion** ([arxiv 2508.19897](https://arxiv.org/abs/2508.19897))
Theory of conditional-entropy production during the generative
process. Sample-level continuous framework. We cite as broader theoretical support for the conditional-entropy lens on diffusion schedule analysis.

## Cross-method comparison axes (continuous-diffusion precedent)

The principle "compare different forward processes on a common information-content axis instead of on `t`" is established practice on the continuous-diffusion side via log-SNR. We cite these as the precedent our discrete cross-kernel matched-H comparison generalizes.

**Dieleman 2024 — Noise schedules considered harmful** ([sander.ai](https://sander.ai/2024/06/14/noise-schedules.html))
Argues log-SNR is "a direct measure of the amount of information obscured by noise, and is therefore easier to compare across different settings: different models, different noise schedules, but also across VP, VE and sub-VP formulations." Direct precedent for our framing: replace `t` with an information-content axis to make cross-method comparison meaningful. We cite as the explicit statement of the cross-method comparison principle on the continuous side; our work applies the analogous principle to discrete forward kernels using per-position H instead of log-SNR.

**Singhal et al. 2025 — Disentangling Total-Variance and SNR Improves Diffusion Models** ([arxiv 2502.08598](https://arxiv.org/abs/2502.08598))
Decouples total variance from SNR so that VP and VE diffusion can be controlled independently and compared on equal footing. We cite as further evidence that the continuous-diffusion field treats SNR matching (not `t`-matching) as the principled cross-method comparison axis, supporting our analogous matched-per-position-H choice on the discrete side.

## Discrete-Gaussian duality and information-theoretic frameworks bridging discrete/continuous

These results either (a) prove discrete and continuous forward processes are mathematically equivalent under specific projections, or (b) port the I-MMSE machinery to the discrete setting. Both justify treating a single information-content axis as well-defined across both kernel families.

**Latent Shadows — 2026** ([arxiv 2602.00792](https://arxiv.org/abs/2602.00792))
Proves a **Gaussian-discrete duality** for masked diffusion: the
masked discrete process arises as the projection of a continuous Gaussian process via a maximum-value index preservation (argmax) mechanism, and taking the argmax of a Gaussian latent at any diffusion step produces a categorical distribution identical to that of a Uniform-state discrete diffusion. We cite as the strongest theoretical justification that Gaussian and discrete kernels can be put on a common axis — they are the same process up to projection — which is precisely the equivalence our matched-H protocol exploits empirically.

**Information-Theoretic Discrete Diffusion — Jeon et al., NeurIPS 2025** ([arxiv 2510.24088](https://arxiv.org/abs/2510.24088))
Establishes **I-MDSE** (Information–Minimum Denoising Score Entropy) and **I-MDCE** (Information–Minimum Denoising Cross-Entropy) — the discrete analogs of the I-MMSE identity. Connects mutual information between data and its diffused version to the minimum denoising-loss values for discrete kernels (CTMC and masked). We cite as the formal information-theoretic foundation for treating MI/H as the right axis on which to compare discrete-diffusion forward processes, with the same rigor as I-MMSE provides for continuous diffusion.

**Information-Theoretic Diffusion — Kong & Cui, ICLR 2023** ([arxiv 2302.03792](https://arxiv.org/abs/2302.03792))
Connects continuous diffusion to the I-MMSE identity, framing denoising losses as MI-equivalent quantities and using this to derive likelihood estimators. Background context: original I-MMSE-based unified treatment of continuous diffusion that the discrete I-MDSE / I-MDCE results above generalize.

**MMG: MI Estimation via the MMSE Gap in Diffusion — 2025** ([arxiv 2509.20609](https://arxiv.org/abs/2509.20609))
Uses MMSE gaps between forward processes to estimate mutual information. We cite as evidence that MI gaps between forward processes are an empirically computable quantity — the methodological precedent for the optional empirical entropy-gap measurement in our protocol Step 6.

## Adjacent: entropy/distributional control of a single forward process

These papers use information-theoretic quantities to *design* or *control* a single forward process, not to put multiple forward processes on a common comparison axis. We cite them to distinguish their within-process scope from our cross-process comparison scope.

**Constant Rate Scheduling — Okada et al. 2024/2026** ([arxiv 2411.12188](https://arxiv.org/abs/2411.12188))
Optimizes a noise schedule so the *rate of change* of the diffused distribution under a chosen discrepancy measure is constant in `t`. Within-process schedule design. We cite as a related but distinct framework: same family of "use a distributional/information-theoretic quantity as the time coordinate" reasoning, but applied to schedule design within a single forward process rather than to cross-method comparison.

**Entropy-Controlled Flow Matching — 2026** ([arxiv 2602.22265](https://arxiv.org/abs/2602.22265))
Enforces a global entropy-rate budget constraint on the forward
process to prevent low-entropy bottlenecks. Within-process entropy control. We cite as evidence that entropy-rate is recognized as a load-bearing design quantity in modern flow/diffusion work; same lens as ours, again applied within rather than across processes.

**Soft Diffusion — Daras et al. 2022** ([arxiv 2209.05442](https://arxiv.org/abs/2209.05442))
Unified score-matching objective for general linear corruptions (Gaussian blur, masking, etc.) with a principled method for selecting corruption levels. Adjacent: handles a family of forward processes under one objective, but the comparison axis is the corruption operator's spectrum rather than entropy/MI, and the goal is unified training rather than matched-information cross-method evaluation.

## Cross-kernel comparisons in discrete diffusion (what fairness controls prior work has used)

Prior discrete-diffusion papers that compare across forward kernels do so with architecture and compute held fixed, but allow each kernel to use its own best-found noise schedule — none match per-position information content across kernels. We cite these as the established cross-kernel comparison practice that our matched-H protocol intends to improve upon.

**D3PM cross-kernel benchmarks — Austin et al. 2021** ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006))
Reports text8 NLL (absorbing 1.45 vs uniform 1.61 vs NN 1.59 bits/char), LM1B perplexity (absorbing 76.9 vs uniform 137.9 vs NN 149.5), and CIFAR-10 FID/IS across absorbing, uniform, discretized-Gaussian, and nearest-neighbor kernels. Fairness controls: **same architecture per modality**, **same training budget**, **best-found schedule per kernel** (linear for Gauss, cosine for uniform, MI-linear for absorbing/NN). Notably the per-kernel MI schedule is used as a design tool for individual kernels, *not* as a matched-information axis across kernels — the closest precedent to our methodology but used differently.

**SEDD — Lou et al., ICML 2024** ([arxiv 2310.16834](https://arxiv.org/abs/2310.16834))
Score-entropy discrete diffusion. Reports absorbing vs uniform variants on language-modeling perplexity and notes "Uniform does not produce the same linear tradeoff curve as absorbing, most likely due to a bottleneck in generation quality." Fairness controls: same architecture, same training, same evaluation metric — no information matching across kernels.

**MD4 — Shi et al., NeurIPS 2024** ([arxiv 2406.04329](https://arxiv.org/abs/2406.04329))
Compares masked (absorbing) diffusion against D3PM-Gauss and Campbell et al. on CIFAR-10 / OpenWebText, reporting MD4 outperforms ordinal-bias kernels. Fairness controls: same architecture and training compute. Already cited above for the "D3PM-Gauss is beaten by plain masking even on images" finding; re-cited here as a cross-kernel comparison example using only architecture/compute matching.

**Unified Discrete Diffusion — Zhao, Ding et al. 2024** ([arxiv 2402.03701](https://arxiv.org/abs/2402.03701))
Unifies discrete-time and continuous-time discrete diffusion under one VLB, simplifying the cross-formulation comparison. The unification is *temporal* (discrete- vs continuous-time) rather than *kernel-level* (absorbing vs uniform vs Gaussian), but provides the cleaner loss machinery our comparison would use.

**MDM-Prime: Beyond Masked and Unmasked — Chao et al. 2025** ([arxiv 2505.18495](https://arxiv.org/abs/2505.18495))
Introduces partial masking as a continuous extension of binary mask/unmask discrete diffusion. Explicitly frames fairness: "Preserving the overall architectural design enables a fair comparison with the baseline" — i.e., architecture-matched comparison is treated as the operative fairness standard. We cite as a contemporary example of the prevailing "same architecture, same training" cross-method fairness convention in discrete diffusion, which our matched-H protocol augments with an additional information-content axis.

## Masked discrete diffusion theory (alternative optimality criteria)

**Pinheiro et al. 2024 — Fisher-Rao Optimal Masked Diffusion** ([arxiv 2508.04884](https://arxiv.org/abs/2508.04884))
Proves the **cosine** schedule is Fisher-Rao-optimal for masked
discrete diffusion under their analysis. Sequence-level optimality result via Fisher-Rao geometry on `p(x_0 | x_t)`. We cite as evidence that linear-in-t entropy is not the unique optimal schedule — other optimality criteria (information geometry) point at different schedules — making "match Uniform's H curve" one defensible target among several rather than the universal optimum.

## Foundational diffusion (background context)

**Improved DDPM — Nichol & Dhariwal 2021** ([arxiv 2102.09672](https://arxiv.org/abs/2102.09672))
Introduces the **cosine noise schedule** for continuous diffusion.
Cited as the well-known empirical finding that linear schedules are suboptimal in image diffusion, supporting the "Uniform's H curve isn't necessarily optimal" caveat.

**EDM — Karras et al. 2022** ([arxiv 2206.00364](https://arxiv.org/abs/2206.00364))
Uses **log-normal σ distribution** during training rather than
uniform-in-t. Cited as further evidence that uniform-in-t training distributions are not universally optimal — supports keeping "t-distribution match to Uniform" as one fairness axis among several rather than the only correct choice.

**Hoogeboom et al. 2023 — Simple Diffusion** ([arxiv 2301.11093](https://arxiv.org/abs/2301.11093))
Shows optimal noise schedules depend on image resolution. Cited as evidence that the right schedule depends on data, model, and representation — so "the right H curve" is a data-dependent question.

**VDM — Kingma et al. 2021** ([arxiv 2107.00630](https://arxiv.org/abs/2107.00630))
Showed the noise schedule can be learned to maximize the ELBO. Cited in the D5 method description as the precedent for ELBO-derived σ schedules.

**DDPM — Ho et al. 2020** ([arxiv 2006.11239](https://arxiv.org/abs/2006.11239))
Foundational continuous diffusion paper. Background context only — referenced in D5 for the importance-weighted-training framing.

## Music papers don't use Gaussians

Survey of symbolic-music diffusion papers establishing that **no prior symbolic-music diffusion work uses a discretized-Gaussian / ordinal *token* transition kernel** (D3PM-Gauss). The field splits cleanly into (1) *discrete-token* music diffusion, which uses absorbing/masking, uniform/multinomial, VQ, or simplex kernels — never the ordinal Gaussian; and (2) *continuous-space* music diffusion, which does use Gaussian noise, but in a continuous pianoroll/latent space where Gaussian is the native choice — **not** as a discretized ordinal kernel over token ids. This is the gap our discretized-Gaussian-on-ordinal-tokens approach occupies. (Searches: May 2026.)

### Discrete-token music diffusion (no ordinal-Gaussian kernel)

**SCHmUBERT — Plasser, Peter & Widmer 2023** ([arxiv 2305.09489](https://arxiv.org/abs/2305.09489), IJCAI; [code](https://github.com/plassma/symbolic-music-discrete-diffusion))
The flagship discrete-diffusion symbolic-music paper, and the closest prior work to ours. Uses the **absorbing-state (masking)** D3PM formulation (loss on masked tokens, re-weighted per step) — explicitly *not* the discretized-Gaussian kernel, despite operating on ordinal pitch/time tokens.

**VQ Discrete Diffusion for composer style — 2023** ([arxiv 2310.14044](https://arxiv.org/abs/2310.14044))
Discrete diffusion over **VQ codebook indices** (pianoroll → VQ tokens). The token space is learned/categorical, not ordinal, so a Gaussian kernel is inapplicable; uses multinomial/mask-style corruption.

**SYMPLEX — 2024** ([arxiv 2405.12666](https://arxiv.org/abs/2405.12666))
**Simplex diffusion** with vocabulary priors — continuous diffusion on the probability simplex over the token vocabulary, not a discretized ordinal-Gaussian token kernel.

**Token-based Audio Inpainting via Discrete Diffusion — 2025** ([arxiv 2507.08333](https://arxiv.org/abs/2507.08333))
Discrete diffusion over (audio) neural codec tokens; masking-style corruption. Adjacent rather than symbolic, but same kernel family — not ordinal Gaussian.

**Deterministic discrete diffusion for melodic continuation — 2025** ([Automatika](https://www.tandfonline.com/doi/full/10.1080/00051144.2025.2591993))
Discrete-token melodic continuation via (deterministic) discrete diffusion; absorbing/uniform-style, not ordinal Gaussian.

**Efficient Long-Sequence Diffusion for Symbolic Music — 2026** ([arxiv 2603.00576](https://arxiv.org/abs/2603.00576))
Long-sequence symbolic-music diffusion; token-based, no ordinal-Gaussian kernel.

### Continuous-space music diffusion (Gaussian noise, but NOT a discrete ordinal kernel)

These *do* use Gaussian noise — the point to flag — but the noise lives in a continuous pianoroll-image or VAE-latent space, so it is standard continuous DDPM, **not** a discretized-Gaussian transition matrix over ordinal token ids. They are the continuous-relaxation alternative to our approach, not instances of it.

**Mittal et al. 2021 — Symbolic Music Generation with Diffusion Models** ([arxiv 2103.16091](https://arxiv.org/abs/2103.16091))
Continuous Gaussian diffusion over **MusicVAE latent** sequences.

**Polyffusion — 2023** ([arxiv 2307.10304](https://arxiv.org/abs/2307.10304))
Continuous Gaussian (UNet/latent) diffusion on **image-like pianorolls** with chord/texture controls.

**DiffuseRoll — 2023** ([arxiv 2303.07794](https://arxiv.org/abs/2303.07794))
Continuous-domain pianoroll diffusion, multi-track/multi-category.

**Atassi 2023 — Generating Symbolic Music using Diffusion Models** ([arxiv 2303.08385](https://arxiv.org/abs/2303.08385))
Continuous pianoroll diffusion.

**Non-Differentiable Rule-Guided Diffusion (SCG) — 2024** ([arxiv 2402.14285](https://arxiv.org/abs/2402.14285))
Continuous pianoroll diffusion with plug-in rule guidance.

**Mamba-Diffusion w/ Learnable Wavelet — 2025** ([arxiv 2505.03314](https://arxiv.org/abs/2505.03314))
Continuous 2-channel pianoroll diffusion.

**SSM-based Symbolic Music Diffusion — 2025** ([arxiv 2507.20128](https://arxiv.org/html/2507.20128v1))
Structured-state-space diffusion backbone; continuous representation.

**Takeaway:** the discretized-Gaussian ordinal *token* kernel is unused in symbolic music — discrete-token works chose masking/uniform/VQ, continuous works went Gaussian-in-continuous-space. So our approach is genuinely under-explored *for music*, but note (a) MD4 ([arxiv 2406.04329](https://arxiv.org/abs/2406.04329)) reports D3PM-Gauss is *beaten by plain masking even on images*, and (b) the modern way to inject ordinal/similarity structure is continuous augmentation (CADD, [arxiv 2510.01329](https://arxiv.org/abs/2510.01329)) or metric/OT paths, not a fixed Gaussian transition matrix — so the "no one used it for music" gap is partly a gap of demonstrated value, not just of attempt.
