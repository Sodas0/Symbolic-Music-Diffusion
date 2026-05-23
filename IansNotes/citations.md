# Citations

Key papers for the Gaussian corruption / entropy-based schedule design work. Each entry includes a 1–2 sentence summary of what we use it for.

## Discrete diffusion: entropy-based schedule design (per-position)

**D3PM — Austin et al. 2021** ([arxiv 2107.03006](https://arxiv.org/abs/2107.03006))
Canonical discrete diffusion paper. Appendix A.7 derives the
mutual-information-based noise schedule using **per-token marginal entropy** with empirical token frequencies. Direct precedent for our per-position framing and the source of the `H(X | X̃) = t · log(N)` formula for masking and the marginals from which we derive the uniform-kernel analog `H₂(t) + t · log(N)`. D4's σ formula is set so the Gaussian channel's differential entropy matches this curve.

## Discrete diffusion: per-position vs sequence-level entropy (the "entropy gap")

**DUS — Luxembourg et al. 2025** ([arxiv 2506.19037](https://arxiv.org/abs/2506.19037))
Formalizes the **entropy gap** `Δ(I_t; S_t) := Σ H(X_i | S_t) − H(X_{I_t} | S_t)` between per-position-sum and joint conditional entropy in masked discrete diffusion. Frames the per-position sum as a "tractable surrogate for the intractable joint" with the gap quantifying theapproximation error. Caveat: their setting is *reverse/sampling-timeparallel unmasking*, not forward-schedule design — but the mathematical machinery is the same. We cite for the entropy-gapterminology and the formal acknowledgment that per-position H is aknown approximation to joint H in discrete diffusion.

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
