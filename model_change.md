# Model changes vs. upstream MDLM DiT

This document enumerates every divergence between `model.py` and the
upstream reference at `mdlm/original_files/models/dit.py`
(Sahoo et al., NeurIPS 2024). It covers both the changes carried forward
from the original port and the architectural changes added during this
project.

The bulk of the file (DiT building blocks: `bias_dropout_add_scale`,
`Rotary`, `LayerNorm`, `residual_linear`, `TimestepEmbedder`,
`LabelEmbedder`, `EmbeddingLayer`) is unchanged from upstream.

---

## 1. Architectural / behavioral changes

### 1.1 Per-position, per-category conditioning (replaces global sigma broadcast)

Upstream feeds a single scalar `sigma` per sample. Internally:

```python
c = F.silu(self.sigma_map(sigma))      # [B, cond_dim]
```

That one vector is broadcast over the sequence (via a `[:, None]` insertion
inside each block's adaLN call).

Current model:

- Accepts `sigma` of shape `[B, corrupt_dims]` — one corruption-level
  scalar *per category*. `corrupt_dims` is a new `ModelConfig` field.
- Internally prepends a fifth slot of zeros for PAD positions, so the
  model owns PAD handling and callers never have to construct a PAD slot.
  After the prepend, the slot order is `[PAD=0, pitch, vel, dur, ts]` and
  lines up exactly with `id_categories` (the new vocab → category table).
- Embeds each slot via `TimestepEmbedder` + SiLU, then gathers the
  per-position conditioning vector by looking up each token's category:
  `c[b, s] = c_per_cat[b, id_categories[indices[b, s]]]`.
- Result: `c` is `[B, S, cond_dim]` — every position gets the conditioning
  vector for its own category.

Downstream impact: the `[:, None]` expansion in both `DDiTBlock.forward`
and `DDitFinalLayer.forward`'s adaLN calls is removed, because `c`
already carries the sequence dimension.

`corrupt_dims=1` is treated as the legacy "global sigma" case: the
`clamp(max=self.corrupt_dims)` collapses every real category onto the
single user-controlled slot, so the per-position machinery degenerates to
"one shared sigma for all real tokens" while keeping the PAD slot
separate. Mathematically identical to upstream's broadcast path; the
extra adaLN compute (per-position instead of per-sample) is the only
runtime cost.

### 1.2 Per-position category restriction on output logits

New in `DIT.forward`. After running the blocks and the final layer, every
logit corresponding to a vocab id in a *different* category than the
input position's category is set to `-inf`:

```python
allow = categories.unsqueeze(-1) == self.id_categories.view(1, 1, -1)
x = x.masked_fill(~allow, float('-inf'))
```

After softmax those positions become 0, so the model can never predict
a token outside the input's category. This works because the corruptor
preserves category (category-specific MASK tokens and category-clamped
gaussian noise both stay within their partition), so the category is
recoverable from `indices`.

A new `build_category_table()` helper produces the lookup `[V]`
LongTensor; it's registered as a non-persistent buffer
`self.id_categories` so it follows `.to(device)` without polluting the
state dict.

### 1.3 Copy-through behavior for absorbing-state prediction masks

New optional `prediction_mask` argument to `DIT.forward`. At positions
where `prediction_mask == 0`, every logit except the input token's gets
`-inf`. After softmax this yields a one-hot at `indices[b, s]`, giving
zero cross-entropy when the target equals the input — which is exactly
what absorbing-state masked diffusion needs for unmasked positions.

This block is a no-op when `prediction_mask` is `None`, which is the
expected setting for the gaussian-corruption training path.

### 1.4 Attention masking via `attention_mask`

Upstream `DDiTBlock.forward` has no notion of PAD attention. It packs the
batch into a flat sequence for flash-attn's varlen kernel and assumes
every position is real.

Current model:

- `DIT.forward` now accepts an `attention_mask` parameter and threads it
  into every block.
- `DDiTBlock.forward` accepts `attention_mask` and uses it on the SDPA
  fallback path: the mask is reshaped to `[B, 1, 1, S]` (bool, True =
  attend) and passed to `F.scaled_dot_product_attention` as `attn_mask`,
  preventing any query from attending to PAD keys.
- The flash-attn path is left unchanged for now (a TODO comment notes
  that flash-attn's varlen API needs unpadded/packed sequences rather
  than an `attn_mask` argument). With `_HAS_FLASH_ATTN=False` the SDPA
  branch is exercised, which is the relevant path for Pascal-class GPUs.

### 1.5 SDPA fallback for attention (no-flash-attn environments)

Upstream is hard-coded to `flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func`.

Current model:

- Wraps the `flash_attn` import in `try`/`except ImportError`, exposes
  `_HAS_FLASH_ATTN`.
- `DDiTBlock.forward` branches on `_HAS_FLASH_ATTN`. The fallback unbinds
  the packed QKV, transposes to `[B, H, S, D]`, and runs
  `F.scaled_dot_product_attention(q, k, v, attn_mask=..., is_causal=False)`.
- A new `_apply_rotary_emb_fallback()` mirrors flash-attn's rotary
  convention (non-interleaved, Q+K rotated, V identity) in pure PyTorch.
  `apply_rotary_pos_emb` dispatches to flash-attn or the fallback based
  on `_HAS_FLASH_ATTN`.

### 1.6 Autocast moved out of the model (trainer-controlled)

Upstream wraps the block stack inside `DIT.forward` with
`torch.cuda.amp.autocast(dtype=torch.bfloat16)`. The model owns the
precision decision.

Current model: the in-model autocast wrapper is removed entirely.
Mixed precision is now controlled by the *trainer* (`train.py`), which
opens an outer `torch.amp.autocast(device_type='cuda', dtype=...)`
context around the forward+loss. The trainer auto-detects bf16 support
via `torch.cuda.is_bf16_supported()` and falls back to fp32 on CPU or
pre-Ampere GPUs (e.g. Pascal). bf16 has fp32's exponent range so no
`torch.amp.GradScaler` is needed.

The two `with torch.amp.autocast('cuda', enabled=False):` scopes that
remain inside `LayerNorm.forward` and around `apply_rotary_pos_emb` are
preserved: they locally force fp32 for those numerically-sensitive ops
even when an outer bf16 autocast is active, which is the correct
behavior.

### 1.7 Gradient checkpointing toggle on `DIT`

New `self.gradient_checkpointing` attribute on `DIT` (default `False`;
the trainer flips it on via `model.gradient_checkpointing = True`).
When the flag is set *and* `self.training` is `True`, the block loop in
`DIT.forward` wraps each `DDiTBlock` call in
`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`:

```python
if self.gradient_checkpointing and self.training:
    x = torch.utils.checkpoint.checkpoint(
        self.blocks[i], x, rotary_cos_sin, c, attention_mask,
        use_reentrant=False,
    )
else:
    x = self.blocks[i](x, rotary_cos_sin, c, attention_mask, seqlens=None)
```

Each block's internal activations are discarded after the forward pass
and recomputed during backward, trading roughly +33% wall-clock per
training step for an O(n_blocks) → O(1) reduction in activation memory.
This is required to fit the larger presets (`small`, `medium`) on a
single consumer GPU at the diffusion-style batch sizes the trainer
targets. Evaluation runs (`self.training == False`) automatically skip
the checkpoint wrap so val/test paths see no extra compute.

The associated JIT-vs-plain-Python change to
`DDiTBlock._get_bias_dropout_scale` was required to make this
interoperate cleanly with `torch.amp.autocast`; see §3 below.

---

## 2. Output shape / interface changes

| | Upstream | Current |
|---|---|---|
| `DIT.forward` signature | `(indices, sigma)` | `(indices, sigma, attention_mask, prediction_mask=None)` |
| `sigma` shape | `[B]` | `[B, corrupt_dims]` (legacy `[B]` still supported when `corrupt_dims=1`) |
| `DDiTBlock.forward` signature | `(x, rotary_cos_sin, c, seqlens=None)` | `(x, rotary_cos_sin, c, attention_mask, seqlens=None)` |
| `c` shape inside blocks | `[B, cond_dim]` (broadcast to seq) | `[B, S, cond_dim]` (per-position) |
| Output logits | unrestricted over `V` | masked: wrong-category positions get `-inf`; if `prediction_mask=0`, all non-input logits get `-inf` |

---

## 3. Infrastructure / housekeeping changes (no model-math impact)

- **Dropped `huggingface_hub.PyTorchModelHubMixin` parent on `DIT`.**
  Not used in this project, so it's gone along with the import.

- **Dropped OmegaConf dict-coercion in `DIT.__init__`.** Upstream did
  `if type(config) == dict: config = omegaconf.OmegaConf.create(config)`;
  removed since configs are constructed directly from the new dataclass.

- **Replaced YAML model configs with `ModelConfig` dataclass + `PRESETS`
  dict.** Sizes `micro` / `tiny` / `small` / `medium` are now defined in
  Python alongside the model code instead of in `mdlm/configs/model/*.yaml`.
  New `build_dit()` helper builds the `SimpleNamespace(model=cfg)`
  wrapper so DIT's `config.model.X` access pattern continues to work.

- **New `corrupt_dims: int = 4` field on `ModelConfig`.** Controls how
  many caller-facing sigma slots the model expects (PAD slot is internal
  and not counted).

- **Autocast API modernized.** `torch.cuda.amp.autocast(...)` →
  `torch.amp.autocast('cuda', ...)` in `LayerNorm.forward` and around the
  rotary application in `DDiTBlock.forward`. Same semantics, current API.

- **`DDiTBlock._get_bias_dropout_scale` no longer returns the JIT-scripted
  fused variants.** Upstream uses `@torch.jit.script`-decorated
  `bias_dropout_add_scale_fused_train` / `_fused_inference`. We now return
  the plain-Python closure from `get_bias_dropout_add_scale(self.training)`
  instead. The two paths are mathematically identical (same underlying
  `bias_dropout_add_scale` call, same args, same gradients) and produce
  bit-identical outputs; the only difference is that TorchScript's fusion
  of the bias+dropout+add+scale chain is no longer applied. Reason for
  the swap: the JIT-scripted versions interact badly with
  `torch.utils.checkpoint` under `torch.amp.autocast` — the recompute
  pass on backward doesn't propagate the outer autocast/RNG context into
  the TorchScript runtime and raises a TorchScript interpreter error.
  The plain-Python closure inherits the outer context cleanly. Perf cost
  is negligible (these pointwise ops aren't the bottleneck).

- **Minor whitespace/comment differences.** No behavioral effect.
