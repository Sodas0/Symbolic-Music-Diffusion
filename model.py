"""DiT denoising

Architecture is taken verbatim from MDLM (Sahoo et al., NeurIPS 2024),
mdlm/models/dit.py. Only changes vs. upstream: dropped the
huggingface_hub.PyTorchModelHubMixin and the OmegaConf dict-coercion in DIT,
since neither is needed here.

Size presets (`model_config`) replace the per-size YAML configs in
mdlm/configs/model/.
"""

import math
import typing
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
try:
  import flash_attn
  import flash_attn.layers.rotary
  # Flash attention requires Ampere (sm_80) or newer. Turing (sm_75, e.g. RTX
  # 2080 Ti) and older GPUs crash at runtime even if the package is installed.
  _sm = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
  _HAS_FLASH_ATTN = _sm[0] >= 8
except ImportError:
  flash_attn = None
  _HAS_FLASH_ATTN = False
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint  # needed for gradient-checkpointing path in DIT.forward
from einops import rearrange

import tokenizer

torch._C._jit_set_profiling_mode(False)
torch._C._jit_set_profiling_executor(False)
torch._C._jit_override_can_fuse_on_cpu(True)
torch._C._jit_override_can_fuse_on_gpu(True)


# ---------------------------------------------------------------------------
# Size presets
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
  hidden_size: int
  cond_dim: int
  length: int
  n_blocks: int
  n_heads: int
  scale_by_sigma: bool = True
  dropout: float = 0.1
  # Conditioning layout (set from a corruptor's `corruption_dimensions = (cond_groups,
  # cond_global)`): `cond_groups` per-category conditioning values (each spans the
  # n_cat token categories) + `cond_global` sequence-wide values. The flat t_val
  # width the model expects is cond_groups*n_cat + cond_global.
  cond_groups: int = 1
  cond_global: int = 0


#Params:
# micro = 572,761
# tiny = 29,031,641
# small = 93,107,673
# medium = 322,467,545
PRESETS = {
  'micro':  ModelConfig(hidden_size=64,   cond_dim=32,  length=256,  n_blocks=8,  n_heads=4),
  'tiny':   ModelConfig(hidden_size=512,  cond_dim=128, length=1024, n_blocks=8,  n_heads=8),
  'small':  ModelConfig(hidden_size=768,  cond_dim=128, length=1024, n_blocks=12, n_heads=12),
  'medium': ModelConfig(hidden_size=1024, cond_dim=128, length=1024, n_blocks=24, n_heads=16),
}


def build_dit(size_or_config, vocab_size: int) -> 'DIT':
  """Construct a DIT for the given preset name or `ModelConfig`."""
  cfg = size_or_config if isinstance(size_or_config, ModelConfig) else model_config(size_or_config)
  return DIT(SimpleNamespace(model=cfg), vocab_size=vocab_size)


def build_category_table(vocab_size: int) -> torch.Tensor:
  """[V] LongTensor mapping each vocab id to its category id.

  0 = PAD, 1 = pitch, 2 = velocity, 3 = duration, 4 = time-shift. Category-
  specific mask tokens (<pMASK>/<vMASK>/<dMASK>/<tMASK>) sit at the start of
  each content range and inherit that range's category. The <NUL> mistake
  token (tokenizer.MISTAKE_ID) lives outside every content range (so the
  corruptors never touch it) but is assigned the pitch category here so the
  logit allow-mask lets pitch positions predict it (insertion targets) and
  NUL inputs get pitch conditioning. Boundaries come from tokenizer.py and
  are the source of truth for the partitioning.
  """
  categories = torch.zeros(vocab_size, dtype=torch.long)
  categories[tokenizer.MISTAKE_ID] = 1 # NUL values are pitch values, this allows them to be predicted for pitch and nothing else, which is what we want.
  categories[tokenizer.PITCH_IDS_START      : tokenizer.VELOCITY_IDS_START  ] = 1
  categories[tokenizer.VELOCITY_IDS_START   : tokenizer.DURATION_IDS_START  ] = 2
  categories[tokenizer.DURATION_IDS_START   : tokenizer.TIME_SHIFT_IDS_START] = 3
  categories[tokenizer.TIME_SHIFT_IDS_START : vocab_size               ] = 4
  return categories


# ---------------------------------------------------------------------------
# DiT building blocks (mdlm/models/dit.py, unchanged)
# ---------------------------------------------------------------------------

def bias_dropout_add_scale(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float,
    training: bool) -> torch.Tensor:
  if bias is not None:
    out = scale * F.dropout(x + bias, p=prob, training=training)
  else:
    out = scale * F.dropout(x, p=prob, training=training)

  if residual is not None:
    out = residual + out
  return out


def get_bias_dropout_add_scale(training):
  def _bias_dropout_add(x, bias, scale, residual, prob):
    return bias_dropout_add_scale(
      x, bias, scale, residual, prob, training)

  return _bias_dropout_add


@torch.jit.script
def bias_dropout_add_scale_fused_train(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float) -> torch.Tensor:
  return bias_dropout_add_scale(
    x, bias, scale, residual, prob, True)


@torch.jit.script
def bias_dropout_add_scale_fused_inference(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float) -> torch.Tensor:
  return bias_dropout_add_scale(
    x, bias, scale, residual, prob, False)


# function overload — typed version, picked up by the @torch.jit.script
# `modulate_fused` below at script-compile time. No unsqueeze: callers using
# modulate_fused chunk along dim=2 of `[:, None]`-prefixed tensors, so shift
# and scale already carry the singleton seq dim ([B, 1, dim]).
def modulate(x: torch.Tensor,
             shift: torch.Tensor,
             scale: torch.Tensor) -> torch.Tensor:
  return x * (1 + scale) + shift


@torch.jit.script
def modulate_fused(x: torch.Tensor,
                   shift: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
  return modulate(x, shift, scale)


# function overload — shadows the typed version for any plain-Python caller
# that passes [B, dim] chunks (no singleton seq dim). modulate_fused is jit-
# bound to the typed version above and is unaffected by this redefinition.
def modulate(x, shift, scale):
  return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Rotary(torch.nn.Module):
  def __init__(self, dim, base=10_000):
    super().__init__()
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    self.register_buffer('inv_freq', inv_freq)
    self.seq_len_cached = None
    self.cos_cached = None
    self.sin_cached = None

  def forward(self, x, seq_dim=1):
    seq_len = x.shape[seq_dim]
    if seq_len != self.seq_len_cached:
      self.seq_len_cached = seq_len
      t = torch.arange(x.shape[seq_dim], device=x.device).type_as(self.inv_freq)
      freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())
      emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
      self.cos_cached = emb.cos()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
      self.sin_cached = emb.sin()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
      self.cos_cached[:, :, 2, :, :].fill_(1.)
      self.sin_cached[:, :, 2, :, :].fill_(0.)

    return self.cos_cached, self.sin_cached


def rotate_half(x):
  x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
  return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb_fallback(qkv, cos, sin):
  """Pure-PyTorch rotary for [B, S, 3, H, D] qkv when flash_attn is missing.

  Rotates Q (index 0) and K (index 1); leaves V (index 2) unchanged. Matches
  flash_attn's non-interleaved rotary convention: out[..., :D/2] = x1*cos -
  x2*sin, out[..., D/2:] = x2*cos + x1*sin.
  """
  cos_full = torch.cat([cos, cos], dim=-1)[None, :, None, None, :]
  sin_full = torch.cat([sin, sin], dim=-1)[None, :, None, None, :]
  qk = qkv[:, :, :2]
  qk_rot = qk * cos_full + rotate_half(qk) * sin_full
  return torch.cat([qk_rot, qkv[:, :, 2:3]], dim=2)


def apply_rotary_pos_emb(qkv, cos, sin):
  cos = cos[0, :, 0, 0, :cos.shape[-1] // 2]
  sin = sin[0, :, 0, 0, :sin.shape[-1] // 2]
  if _HAS_FLASH_ATTN:
    return flash_attn.layers.rotary.apply_rotary_emb_qkv_(qkv, cos, sin)
  return _apply_rotary_emb_fallback(qkv, cos, sin)


class LayerNorm(nn.Module):
  def __init__(self, dim):
    super().__init__()
    self.weight = nn.Parameter(torch.ones([dim]))
    self.dim = dim

  def forward(self, x):
    with torch.amp.autocast('cuda', enabled=False):
      x = F.layer_norm(x.float(), [self.dim])
    return x * self.weight[None, None, :]


def residual_linear(x, W, x_skip, residual_scale):
  dim_out, dim_in = W.shape[0], W.shape[1]
  return torch.addmm(
    x_skip.view(-1, dim_out),
    x.view(-1, dim_in),
    W.T,
    alpha=residual_scale).view(*x.shape[:-1], dim_out)


class TimestepEmbedder(nn.Module):
  def __init__(self, hidden_size, frequency_embedding_size=256):
    super().__init__()
    self.mlp = nn.Sequential(
      nn.Linear(frequency_embedding_size, hidden_size, bias=True),
      nn.SiLU(),
      nn.Linear(hidden_size, hidden_size, bias=True))
    self.frequency_embedding_size = frequency_embedding_size

  @staticmethod
  def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
      - math.log(max_period)
      * torch.arange(start=0, end=half, dtype=torch.float32)
      / half).to(device=t.device)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
      embedding = torch.cat(
        [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

  def forward(self, t):
    t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
    t_emb = self.mlp(t_freq)
    return t_emb


class LabelEmbedder(nn.Module):
  def __init__(self, num_classes, cond_size):
    super().__init__()
    self.embedding_table = nn.Embedding(num_classes + 1, cond_size)
    self.num_classes = num_classes

  def forward(self, labels):
    embeddings = self.embedding_table(labels)
    return embeddings


class DDiTBlock(nn.Module):
  def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4, dropout=0.1):
    super().__init__()
    self.n_heads = n_heads

    self.norm1 = LayerNorm(dim)
    self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
    self.attn_out = nn.Linear(dim, dim, bias=False)
    self.dropout1 = nn.Dropout(dropout)

    self.norm2 = LayerNorm(dim)
    self.mlp = nn.Sequential(
      nn.Linear(dim, mlp_ratio * dim, bias=True),
      nn.GELU(approximate='tanh'),
      nn.Linear(mlp_ratio * dim, dim, bias=True))
    self.dropout2 = nn.Dropout(dropout)
    self.dropout = dropout

    self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)
    self.adaLN_modulation.weight.data.zero_()
    self.adaLN_modulation.bias.data.zero_()

  def _get_bias_dropout_scale(self):
    # The JIT-scripted fused variants (bias_dropout_add_scale_fused_train/_inference)
    # interact badly with torch.utils.checkpoint + autocast: on the recompute pass,
    # the outer autocast/RNG context isn't propagated into the TorchScript runtime,
    # which surfaces as a "TorchScript interpreter" RuntimeError during backward.
    # The plain-Python closure from get_bias_dropout_add_scale inherits the outer
    # autocast context cleanly. The perf cost is negligible -- these are tiny
    # pointwise ops, not the compute bottleneck.
    return get_bias_dropout_add_scale(self.training)

  def forward(self, x, rotary_cos_sin, c, attention_mask, seqlens=None):
    batch_size, seq_len = x.shape[0], x.shape[1]

    bias_dropout_scale_fn = self._get_bias_dropout_scale()

    (shift_msa, scale_msa, gate_msa, shift_mlp,
     scale_mlp, gate_mlp) = self.adaLN_modulation(c).chunk(6, dim=2)

    x_skip = x
    x = modulate_fused(self.norm1(x), shift_msa, scale_msa)

    qkv = self.attn_qkv(x)
    qkv = rearrange(qkv,
                    'b s (three h d) -> b s three h d',
                    three=3,
                    h=self.n_heads)
    with torch.amp.autocast('cuda', enabled=False):
      cos, sin = rotary_cos_sin
      qkv = apply_rotary_pos_emb(
        qkv, cos.to(qkv.dtype), sin.to(qkv.dtype))

    if _HAS_FLASH_ATTN:
      qkv_flat = rearrange(qkv, 'b s ... -> (b s) ...')
      if seqlens is None:
        cu_seqlens = torch.arange(
          0, (batch_size + 1) * seq_len, step=seq_len,
          dtype=torch.int32, device=qkv_flat.device)
      else:
        cu_seqlens = seqlens.cumsum(-1)
      x = flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func(
        qkv_flat, cu_seqlens, seq_len, 0., causal=False)
      x = rearrange(x, '(b s) h d -> b s (h d)', b=batch_size)
    else:
      # SDPA fallback: all sequences in this batch share length, so the varlen
      # path collapses to a regular padded attention. qkv: [B, S, 3, H, D] ->
      # Q/K/V each [B, H, S, D] for SDPA.
      q, k, v = qkv.unbind(dim=2)
      q = q.transpose(1, 2)
      k = k.transpose(1, 2)
      v = v.transpose(1, 2)
      # TODO: This attention masking method won't work with flash attention due to API differences
      attn_mask = attention_mask.bool()[:, None, None, :] # Get the attention mask set up to broadcast over the input
      x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
      x = rearrange(x.transpose(1, 2), 'b s h d -> b s (h d)')

    x = bias_dropout_scale_fn(self.attn_out(x),
                              None,
                              gate_msa,
                              x_skip,
                              self.dropout)

    x = bias_dropout_scale_fn(
      self.mlp(modulate_fused(
        self.norm2(x), shift_mlp, scale_mlp)),
      None, gate_mlp, x, self.dropout)
    return x


class EmbeddingLayer(nn.Module):
  def __init__(self, dim, vocab_dim):
    super().__init__()
    self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
    torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

  def forward(self, x):
    return self.embedding[x]


class DDitFinalLayer(nn.Module):
  def __init__(self, hidden_size, out_channels, cond_dim):
    super().__init__()
    self.norm_final = LayerNorm(hidden_size)
    self.linear = nn.Linear(hidden_size, out_channels)
    self.linear.weight.data.zero_()
    self.linear.bias.data.zero_()

    self.adaLN_modulation = nn.Linear(cond_dim,
                                      2 * hidden_size,
                                      bias=True)
    self.adaLN_modulation.weight.data.zero_()
    self.adaLN_modulation.bias.data.zero_()

  def forward(self, x, c):
    shift, scale = self.adaLN_modulation(c).chunk(2, dim=2)
    x = modulate_fused(self.norm_final(x), shift, scale)
    x = self.linear(x)
    return x


class DIT(nn.Module): # Diffusion Transformer (DIT)
  def __init__(self, config, vocab_size: int):
    super().__init__()
    self.config = config
    self.vocab_size = vocab_size
    self.vocab_embed = EmbeddingLayer(config.model.hidden_size,
                                      vocab_size)
    self.rotary_emb = Rotary(
      config.model.hidden_size // config.model.n_heads)

    blocks = []
    for _ in range(config.model.n_blocks):
      blocks.append(DDiTBlock(config.model.hidden_size,
                              config.model.n_heads,
                              config.model.cond_dim,
                              dropout=config.model.dropout))
    self.blocks = nn.ModuleList(blocks)

    self.output_layer = DDitFinalLayer(
      config.model.hidden_size,
      vocab_size,
      config.model.cond_dim)
    self.scale_by_sigma = config.model.scale_by_sigma

    # Per-position category restriction: at each position, only logits for
    # vocab ids in the input token's category survive. (For use see
    # id_categories in the forward pass).
    # register_buffer: attach a non-learnable tensor that follows .to(device)
    # with the module; persistent=False keeps it out of state_dict since the
    # table is rebuilt from the tokenizer on every __init__.
    self.register_buffer('id_categories',
                         build_category_table(vocab_size),
                         persistent=False)

    # --- conditioning: per-token corruption levels -> adaLN vector -------------
    # A corruptor declares (cond_groups, cond_global): `cond_groups` per-category
    # values (each spanning the n_cat token categories) followed by `cond_global`
    # sequence-wide values, so the flat t_val width is cond_groups*n_cat + cond_global.
    self.n_cat       = int(self.id_categories.max())                   # 4 token content categories
    self.cond_groups = config.model.cond_groups
    self.cond_global = config.model.cond_global
    self.corrupt_dims = self.cond_groups * self.n_cat + self.cond_global   # flat t_val width
    # Project each token's conditioning scalars (its category's group values +
    # the globals) to cond_dim for adaLN. Distinct input slots keep every field
    # identifiable -- no summing -- so e.g. insert vs delete (or prob vs std)
    # can't be swapped without changing the conditioning.
    self.cond_proj = nn.Sequential(
        nn.Linear(self.cond_groups + self.cond_global, config.model.cond_dim),
        nn.SiLU(),
        nn.Linear(config.model.cond_dim, config.model.cond_dim))

    # Gradient checkpointing toggle. When True (and the module is in train mode),
    # DIT.forward wraps each DDiTBlock call in torch.utils.checkpoint, which
    # discards the block's internal activations after forward and re-runs the
    # block during backward to recompute them. Activation memory drops from
    # roughly O(n_blocks) to roughly O(1); cost is one extra forward pass per
    # training step (~+33% wall time). The trainer flips this on by setting
    # `model.gradient_checkpointing = True` after construction.
    self.gradient_checkpointing = False


  def _get_bias_dropout_scale(self):
    if not _HAS_FLASH_ATTN:
      return get_bias_dropout_add_scale(self.training)
    if self.training:
      return bias_dropout_add_scale_fused_train
    else:
      return bias_dropout_add_scale_fused_inference

  def forward(self, indices, sigma, attention_mask, prediction_mask = None):
    x = self.vocab_embed(indices)
    B, S = indices.shape
    if sigma.shape[1] != self.corrupt_dims:
      raise ValueError(f"sigma has width {tuple(sigma.shape)}, expected [B, {self.corrupt_dims}]")
    sigma = sigma.reshape(B, self.corrupt_dims).float()                   # [B, corrupt_dims] flat t_vals

    # Build each token's conditioning vector, then project to cond_dim for adaLN.
    cats    = self.id_categories[indices]                                # [B, S]  token category, 0 = PAD
    non_pad = (cats > 0).unsqueeze(-1)                                   # [B, S, 1]
    cat0    = (cats - 1).clamp(min=0)                                    # [B, S]  0-indexed category (PAD -> 0, zeroed below)
    parts = []
    for g in range(self.cond_groups):                                    # each per-category group (prob, std, ...)
      idx = g * self.n_cat + cat0                                        # [B, S]  this token's flat slot for group g
      parts.append(torch.gather(sigma, 1, idx).unsqueeze(-1))            # [B, S, 1]  that group's value for the token's category
    if self.cond_global:                                                 # sequence-wide globals (insert/delete): same for every token
      glob = sigma[:, self.cond_groups * self.n_cat:]                    # [B, cond_global]
      parts.append(glob.unsqueeze(1).expand(B, S, self.cond_global))     # [B, S, cond_global]
    vec = torch.cat(parts, dim=-1)                                       # [B, S, cond_groups + cond_global]
    c   = self.cond_proj(vec) * non_pad                                  # [B, S, cond_dim];  PAD -> 0

    rotary_cos_sin = self.rotary_emb(x)

    # AMP note: there is intentionally NO inner autocast context here. The trainer
    # opens an outer `torch.amp.autocast('cuda', dtype=torch.bfloat16)` around the
    # whole forward pass when AMP is enabled. The `enabled=False` autocast scopes
    # inside LayerNorm.forward (line ~219) and apply_rotary_pos_emb (line ~317)
    # still locally force fp32 even under that outer context, which is what we want
    # for those numerically-sensitive ops. On hardware without bf16 (Pascal etc.)
    # the trainer simply leaves autocast disabled and everything runs fp32.
    for i in range(len(self.blocks)):
      if self.gradient_checkpointing and self.training:
        # Gradient checkpointing: don't keep this block's intermediate activations
        # around for backward. Instead, save only the inputs to the block and let
        # autograd re-run the block's forward pass when backward gets here. Saves
        # a lot of activation memory at the cost of one extra forward per step.
        # use_reentrant=False is the modern API: it integrates cleanly with autograd
        # graph tracking, supports tuple inputs (rotary_cos_sin is a (cos, sin)
        # tuple), and doesn't require special handling for non-tensor kwargs.
        x = torch.utils.checkpoint.checkpoint(
            self.blocks[i], x, rotary_cos_sin, c, attention_mask,
            use_reentrant=False,
        )
      else:
        x = self.blocks[i](x, rotary_cos_sin, c, attention_mask, seqlens=None)
    x = self.output_layer(x, c)


    # Restrict each position to its input token's category. Relies on the
    # corruptor preserving category (category-specific MASK tokens) so the
    # category is recoverable from `indices`.

    # Get category for each id in the sequeence
    categories = self.id_categories[indices]                              # [B, S]
    # allow = False along vocab dimension where the vocab token catagory != sequence token catagory
    # In other words, True where the candidate vocab id's category matches the input position's category
    allow = categories.unsqueeze(-1) == self.id_categories.view(1, 1, -1)  # [B, S, V]
    # Put -inf wherever allow = False
    # This means -inf replaces all predictions in wrong catagories
    x = x.masked_fill(~allow, float('-inf'))

    # For absorbing state, we only want to predict masked positions, so we need to prevent
    # other predictions

    # INVARIANT -- prediction_mask must stay post-network: it is applied here, on the
    # final logits, and must NEVER be fed into the transformer blocks / embeddings /
    # conditioning above. For the mistake corruptor the mask is ORACLE information
    # (mask==0 at the velocity/duration slots of inserted notes is equivalent to
    # "this note is an insertion" -- the very thing the pitch slot must learn to
    # detect). Because the network never sees the mask, the NUL decision is trained
    # honestly; wiring the mask in as an input feature would leak the label.

    # For every position where prediction_mask = 0, set all cells in the voccab dimension of x
    # equal to -inf except for the token indicated by the input (indices). After softmax this
    # yields a one-hot at indices[b, s] (zero cross-entropy when target == input).
    if prediction_mask is not None:
      # True for positions where prediction mask == 0
      copy_through = (prediction_mask == 0).unsqueeze(-1)                          # [B, S, 1]
      # All vocab indices
      v_range      = torch.arange(self.vocab_size, device=x.device).view(1, 1, -1) # [1, 1, V]
      # True at every (b, s, v) where v is not the input token at that position
      not_input    = v_range != indices.unsqueeze(-1)                              # [B, S, V]
      # If we are copying the token through and the position in the vocab is different from the
      # input token we want to copy through, then replace it with -inf
      x = x.masked_fill(copy_through & not_input, float('-inf'))

    return x

