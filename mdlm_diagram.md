# MDLM code-flow diagram

Flow of a single training batch through `mdlm/`, traced from CLI invocation
down to the loss tensor. The sampling/inference path is sketched separately
at the bottom.

## Training path

```
                                  ENTRY
┌──────────────────────────────────────────────────────────────────────┐
│ main.py:main()                                  [Hydra config -> DI] │
│   • L.seed_everything(config.seed)                                   │
│   • tokenizer = dataloader.get_tokenizer(config)                     │
│   • dispatch on config.mode: 'train' | 'ppl_eval' | 'sample_eval'    │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ mode=train
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ main.py:_train()                                                     │
│   • train_ds, valid_ds = dataloader.get_dataloaders(config, tok)     │
│   • model = diffusion.Diffusion(config, tokenizer)                   │
│   • trainer = hydra.utils.instantiate(config.trainer, ...)           │
│   • trainer.fit(model, train_ds, valid_ds, ckpt_path=...)            │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
       ┌───────────────────────┴────────────────────────┐
       ▼ DATA SIDE                                      ▼ MODEL SIDE
┌──────────────────────────────┐         ┌──────────────────────────────────┐
│ dataloader.py                │         │ diffusion.py:Diffusion.__init__()│
│  get_tokenizer()             │         │  • picks backbone:               │
│   BERT / GPT2 / Text8        │         │      'dit'  → models.dit.DIT     │
│  get_dataloaders()           │         │      'dimamba' → DiMamba         │
│   → get_dataset()            │         │      'ar'   → AR                 │
│       load HF dataset        │         │  • self.noise =                  │
│       tokenize               │         │      noise_schedule.get_noise()  │
│       _group_texts()         │         │  • self.ema = EMA(...)  (opt.)   │
│        chunk into block_size │         │  • metrics: NLL/BPD/Perplexity   │
│        wrap [BOS]…[EOS]      │         └──────────────────────────────────┘
│   wrap in DataLoader         │
│   batch = {input_ids,        │
│            attention_mask}   │
└──────────────────────────────┘
                               │
                               ▼  (Lightning loop, one batch at a time)
┌──────────────────────────────────────────────────────────────────────┐
│ Diffusion.training_step(batch, idx)                  diffusion.py:390│
│   loss = self._compute_loss(batch, prefix='train')                   │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Diffusion._compute_loss → _loss(input_ids, attention_mask)  L.360/896│
│   _maybe_sub_sample()  – AR shift / text8 crop; SUBS just passes thru│
│   _forward_pass_diffusion(x0)            ← the masked-diffusion core │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Diffusion._forward_pass_diffusion(x0)             diffusion.py:847   │
│                                                                      │
│   t = self._sample_t(B, device)            ┐  rand in (eps, 1]       │
│        antithetic + (opt.) importance      ┘  low-discrepancy        │
│                                                                      │
│   sigma, dsigma = self.noise(t)      ───►  noise_schedule.py         │
│                                            LogLinearNoise.forward    │
│                                              total_noise(t)  = sigma │
│                                              rate_noise(t)   = dσ/dt │
│                                                                      │
│   move_chance = 1 - exp(-sigma)      (per-token mask probability)    │
│                                                                      │
│   xt = self.q_xt(x0, move_chance)   ───►  diffusion.py:575           │
│                                            independent Bernoulli     │
│                                            replace with [MASK]       │
│                                                                      │
│   model_output = self.forward(xt, sigma)  ─►  see DIT box below      │
│                                                                      │
│   ── loss (continuous-time SUBS, T=0) ──                             │
│   log_p = gather(model_output, x0)        log p_θ(x0_ℓ | xt)         │
│   return  -log_p * dsigma / expm1(sigma)                             │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Diffusion.forward(x, sigma)                       diffusion.py:312   │
│   sigma = _process_sigma(sigma)   (squeeze; zero if !time_cond)      │
│   logits = self.backbone(x, sigma) ────────────────►  DIT (below)    │
│   return self._<param>_parameterization(logits, x, sigma)            │
│            'subs'  → zero-mask + carry-over unmask  (eq. 7, paper)   │
│            'd3pm'  → log-softmax (D3PM)                              │
│            'sedd'  → score-entropy form                              │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ models/dit.py : DIT.forward(indices, sigma)             dit.py:359   │
│                                                                      │
│   x = vocab_embed(indices)             EmbeddingLayer (kaiming init) │
│   c = SiLU( sigma_map(sigma) )         TimestepEmbedder: sin/cos+MLP │
│   cos, sin = rotary_emb(x)             Rotary, cached per seq_len    │
│                                                                      │
│   for block in blocks:                 N × DDiTBlock                 │
│     ┌──────────────────────────────────────────────────────────────┐ │
│     │ adaLN_modulation(c) ─► (shift,scale,gate)_msa & _mlp         │ │
│     │ x = x + gate_msa · attn( modulate(LN(x), shift,scale) )      │ │
│     │       attn:  qkv proj → apply_rotary_pos_emb                 │ │
│     │             → flash_attn_varlen_qkvpacked_func               │ │
│     │             → out proj                                       │ │
│     │ x = x + gate_mlp · MLP( modulate(LN(x), shift,scale) )       │ │
│     │       MLP: Linear → GELU(tanh) → Linear  (mlp_ratio=4)       │ │
│     └──────────────────────────────────────────────────────────────┘ │
│                                                                      │
│   logits = output_layer(x, c)          DDitFinalLayer: LN+modulate   │
│                                        → Linear(hidden→vocab)        │
│   return logits  ∈ ℝ^{B × L × V}                                     │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Diffusion._subs_parameterization(logits, xt)      diffusion.py:261   │
│   logits[:,:,MASK]   += -inf      (zero masking probability)         │
│   logits  = log_softmax(logits)                                      │
│   logits[unmasked, :] = -inf      (carry-over: copy clean tokens)    │
│   logits[unmasked, xt] = 0                                           │
│   → returns  log p_θ(· | xt)                                         │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼  (loss returns to _loss → _compute_loss)
       loss = (nlls * attention_mask).sum() / attention_mask.sum()
       metrics.update(nlls, attention_mask)              [NLL, BPD, PPL]
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Lightning: backward + optimizer.step()                               │
│ Diffusion.optimizer_step() — also calls self.ema.update(             │
│    backbone.parameters() ⊕ noise.parameters() )    diffusion.py:254 │
└──────────────────────────────────────────────────────────────────────┘
```

## Sampling path (eval / generation)

```
main.py:generate_samples
  → _load_from_checkpoint                              # restore weights+EMA
  → Diffusion.restore_model_and_sample(num_steps)            (L. 700)
      → Diffusion._sample(num_steps, eps)                    (L. 658)
          xt ← _sample_prior(B, L)        # all [MASK]
          for t = 1 → eps  (T = num_steps):
              if predictor == 'ddpm_cache':
                  _ddpm_caching_update(x, t, dt, p_x0)       (L. 592)
              elif predictor == 'ddpm':
                  _ddpm_update(x, t, dt)                     (L. 612)
              elif predictor == 'analytic':
                  _analytic_update(x, t, step_size)          (L. 773)
          # each step:
          #   sigma_t ← noise(t),  sigma_s ← noise(t-dt)
          #   p_x0 = forward(x, sigma_t).exp()
          #   q_xs = p_x0 · (move_t - move_s); q_xs[MASK] = move_s
          #   sample categorical, but **copy unmasked tokens through**
  → tokenizer.batch_decode(samples)
  → compute_generative_perplexity(text_samples)
```

## File-by-file legend

| File | Role |
|---|---|
| `main.py` | Hydra entry point; dispatches train / ppl-eval / sample. |
| `dataloader.py` | Tokenizer factory, dataset download/cache, `_group_texts` chunking, fault-tolerant samplers. |
| `diffusion.py` | The Lightning module. Holds backbone + noise schedule + EMA, the SUBS/D3PM/SEDD/AR parameterizations, the loss (`_forward_pass_diffusion`), and the samplers (`_ddpm_*`, `_ar_sampler`, semi-AR). |
| `noise_schedule.py` | `Noise.forward(t) → (sigma, dsigma)`. Variants: LogLinear (default), Linear, Geometric, Cosine, CosineSqr. |
| `models/dit.py` | DiT denoiser: `EmbeddingLayer`, `TimestepEmbedder`, `Rotary`, `DDiTBlock` (attn + MLP with adaLN), `DDitFinalLayer`. |
| `models/dimamba.py` | Mamba-block alternative backbone (used for DNA). |
| `models/autoregressive.py` | Causal AR transformer (baseline only). |
| `models/ema.py` | Exponential moving average over `backbone ⊕ noise` params. |
| `utils.py` | `fsspec_exists`, `print_nans`, logger. |
| `configs/` | Hydra-composed YAML: `config.yaml` + `model/{tiny,small,medium,…}.yaml` + `noise/{loglinear,linear,…}.yaml` + `data/…`. |

## One sentence per non-obvious step

- **`_sample_t` (antithetic)** — instead of i.i.d. uniform t per batch element, it stratifies the unit interval, which sharply lowers ELBO variance (paper §3.5.1, "low-discrepancy sampler").
- **`q_xt`** — a *single* Bernoulli mask per token; the masking rate is exactly `1 - exp(-σ)`, so the noise schedule fully determines the corruption rate.
- **`_subs_parameterization`** — implements the paper's two architectural priors: *zero masking probability* (model never predicts `[MASK]`) and *carry-over unmasking* (already-revealed tokens stay revealed). These are what allow Eq. (8) — the simple weighted MLM loss — to drop out of Eq. (9).
- **`(dsigma / expm1(sigma))`** — the SUBS continuous-time NELBO weight from Eq. (11) of the paper, applied per-token to `-log p_θ(x0 | xt)`.
- **`_ddpm_caching_update`** — exploits the fact that, when no token gets unmasked between step `s` and step `t`, the denoiser output is unchanged, so it caches `p_x0` and skips a forward pass; this is the speedup mentioned in §4.1 ("2x inference speed-up").
