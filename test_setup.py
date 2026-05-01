"""Smoke-test the micro DiT + MaskedDiffusion pipeline on a toy dataset.

Pieces exercised:
  • model.py:model_config('micro')         — smallest size preset
  • dummy_dataloader  — 5 hardcoded sentences, char-level vocab
  • DummyStepNoiser   — user-defined schedule (x% masked per step)
  • train.py:MaskedDiffusion               — one training step end-to-end

The forward pass needs CUDA + flash_attn. Structural checks (vocab,
dataloader, noiser, module construction, discrete corruption viz) all
work on CPU thanks to the stubs installed below.
"""

from __future__ import annotations

import sys
import types


# --- flash_attn / omegaconf / huggingface_hub stubs ---------------------
# model.py imports flash_attn at module load. flash_attn is CUDA-only and
# may not be installed; install no-op stubs so we can build the module and
# run the data-side checks regardless. The stubs raise if their callables
# are exercised, which only happens inside DiT.forward.

def _try_import(*paths) -> bool:
  try:
    for p in paths:
      __import__(p)
    return True
  except ImportError:
    return False


def _install_flash_attn_stub() -> bool:
  """Use real flash_attn if installed; otherwise install a stub so module
  construction works on CPU. Returns True iff a stub was installed."""
  if _try_import('flash_attn',
                 'flash_attn.layers.rotary',
                 'flash_attn.flash_attn_interface'):
    return False

  def _unavailable(*_a, **_k):
    raise RuntimeError('flash_attn not installed; forward pass unavailable.')

  fa = types.ModuleType('flash_attn')
  fa_layers = types.ModuleType('flash_attn.layers')
  fa_rotary = types.ModuleType('flash_attn.layers.rotary')
  fa_iface = types.ModuleType('flash_attn.flash_attn_interface')
  fa_rotary.apply_rotary_emb_qkv_ = _unavailable
  fa_iface.flash_attn_varlen_qkvpacked_func = _unavailable
  fa.layers = fa_layers
  fa.flash_attn_interface = fa_iface
  fa_layers.rotary = fa_rotary
  sys.modules['flash_attn'] = fa
  sys.modules['flash_attn.layers'] = fa_layers
  sys.modules['flash_attn.layers.rotary'] = fa_rotary
  sys.modules['flash_attn.flash_attn_interface'] = fa_iface
  return True


_FLASH_ATTN_STUBBED = _install_flash_attn_stub()

import torch  # noqa: E402


def _install_lightning_stub() -> bool:
  """Use real lightning if installed; otherwise install a tiny stub so
  train.py imports. We never call Trainer.fit here, only _compute_loss."""
  if _try_import('lightning'):
    return False

  L_mod = types.ModuleType('lightning')

  class LightningModule(torch.nn.Module):
    def save_hyperparameters(self, *_a, **_k): pass
    def log(self, *_a, **_k): pass
    def log_dict(self, *_a, **_k): pass

  L_mod.LightningModule = LightningModule
  L_mod.pytorch = types.ModuleType('lightning.pytorch')
  L_mod.Trainer = object
  sys.modules['lightning'] = L_mod
  sys.modules['lightning.pytorch'] = L_mod.pytorch
  return True


_LIGHTNING_STUBBED = _install_lightning_stub()

import model as model_lib  # noqa: E402
from train import MaskedDiffusion, NoiseSchedule  # noqa: E402


# ---------------------------------------------------------------------------
# Toy dataset
# ---------------------------------------------------------------------------

SENTENCES = [
  'the quick brown fox jumps over the lazy dog',
  'to be or not to be that is the question',
  'i think therefore i am',
  'all happy families are alike each unhappy family is unhappy',
  'the only thing we have to fear is fear itself',
]

PAD_ID = 0
MASK_ID = 1


def build_vocab(sentences):
  chars = sorted(set(''.join(sentences)))
  stoi = {'<pad>': PAD_ID, '<mask>': MASK_ID}
  for c in chars:
    stoi[c] = len(stoi)
  itos = {i: s for s, i in stoi.items()}
  return stoi, itos


def encode(sentence: str, stoi: dict, length: int) -> list:
  ids = [stoi[c] for c in sentence][:length]
  return ids + [PAD_ID] * (length - len(ids))


def decode(ids, itos) -> str:
  out = []
  for i in ids:
    i = int(i)
    if i == PAD_ID:
      continue
    if i == MASK_ID:
      out.append('#')
    else:
      out.append(itos[i])
  return ''.join(out)


# ---------------------------------------------------------------------------
# Dummy dataloader
# ---------------------------------------------------------------------------

class DummyDataset(torch.utils.data.Dataset):
  def __init__(self, sentences, stoi, length):
    self.examples = [encode(s, stoi, length) for s in sentences]

  def __len__(self):
    return len(self.examples)

  def __getitem__(self, idx):
    ids = torch.tensor(self.examples[idx], dtype=torch.long)
    attn = (ids != PAD_ID).float()
    return {'input_ids': ids, 'attention_mask': attn}


def dummy_dataloader(sentences, stoi, length, batch_size=2):
  return torch.utils.data.DataLoader(
    DummyDataset(sentences, stoi, length),
    batch_size=batch_size,
    shuffle=False,
  )


# ---------------------------------------------------------------------------
# Dummy noise schedule (user-defined: mask x% per step)
# ---------------------------------------------------------------------------

class DummyStepNoiser(NoiseSchedule):
  """User-defined schedule: corrupt `step_pct`% more tokens per step.

  Total steps T = round(100 / step_pct). The continuous-time interface used
  by MaskedDiffusion is the linear-rate schedule p(t) = (1 - eps) * t, so
      sigma(t)  = -log(1 - (1-eps)*t)
      dsigma(t) = (1-eps) / (1 - (1-eps)*t)

  Two corruption operators:
    'mask'    — replace with [MASK]. Absorbing state, monotonic: a single
                u ~ U(0,1) per token determines its reveal-time, and once
                masked it stays masked.
    'uniform' — replace with a uniform draw from `content_id_range`. NOT
                monotonic: each step draws fresh randomness, so a token
                can be re-randomized between adjacent steps. This matches
                D3PM's uniform forward process, which is a random walk on
                the vocabulary rather than an absorbing chain.

  `q_xt(x0, move_chance)` is the marginal corruption sampler used at
  training time; `corrupt_chain(x0)` is the visualization staircase.
  """

  def __init__(self,
               step_pct: float = 10.0,
               corruption: str = 'mask',
               content_id_range: tuple = (0, None),
               eps: float = 1e-3):
    super().__init__()
    if corruption not in ('mask', 'uniform'):
      raise ValueError(f"corruption must be 'mask' or 'uniform', got {corruption}")
    if not (0 < step_pct <= 100):
      raise ValueError(f'step_pct must be in (0, 100], got {step_pct}')
    self.step_pct = step_pct
    self.T = int(round(100 / step_pct))
    self.corruption = corruption
    self.content_low, self.content_high = content_id_range
    self.eps = eps

  def forward(self, t):
    p = (1 - self.eps) * t
    sigma = -torch.log1p(-p)
    dsigma = (1 - self.eps) / (1 - p)
    return sigma, dsigma

  def _replacement(self, x: torch.Tensor) -> torch.Tensor:
    if self.corruption == 'mask':
      return torch.full_like(x, MASK_ID)
    return torch.randint(self.content_low, self.content_high,
                         x.shape, device=x.device, dtype=x.dtype)

  @torch.no_grad()
  def q_xt(self, x0: torch.Tensor, move_chance) -> torch.Tensor:
    """Marginal corruption sampler: each token corrupted i.i.d. w.p. move_chance."""
    move = torch.rand(x0.shape, device=x0.device) < move_chance
    non_pad = (x0 != PAD_ID)
    move = move & non_pad
    return torch.where(move, self._replacement(x0), x0)

  @torch.no_grad()
  def corrupt_chain(self, x0: torch.Tensor) -> list:
    """Return [x_0, x_1, …, x_T] showing the discrete forward process.

    For 'mask' the chain is monotonic. For 'uniform' it is not — each step
    samples fresh randomness, reflecting the underlying random walk.
    """
    non_pad = (x0 != PAD_ID)
    chain = []
    if self.corruption == 'mask':
      u = torch.rand(x0.shape, device=x0.device)
      for k in range(self.T + 1):
        reveal = (u < k / self.T) & non_pad
        chain.append(torch.where(reveal, torch.full_like(x0, MASK_ID), x0))
    else:  # 'uniform' — fresh randomness each step
      for k in range(self.T + 1):
        chain.append(self.q_xt(x0, move_chance=k / self.T))
    return chain


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def main():
  SEQ_LEN = 64           # override the micro preset's length=256
  STEP_PCT = 20.0        # 5 noising steps total
  CORRUPTION = 'mask'    # 'mask' (absorbing) or 'uniform' (random vocab draw)

  cfg = model_lib.model_config('micro', length=SEQ_LEN)
  stoi, itos = build_vocab(SENTENCES)
  vocab_size = len(stoi)

  print('== setup ==')
  print(f'  vocab_size = {vocab_size}  (PAD={PAD_ID}, MASK={MASK_ID})')
  print(f'  model micro: hidden={cfg.hidden_size}, blocks={cfg.n_blocks}, '
        f'heads={cfg.n_heads}, length={cfg.length}')
  print(f'  flash_attn: {"STUB" if _FLASH_ATTN_STUBBED else "real"}   '
        f'lightning: {"STUB" if _LIGHTNING_STUBBED else "real"}')

  loader = dummy_dataloader(SENTENCES, stoi, length=SEQ_LEN, batch_size=2)
  noiser = DummyStepNoiser(
    step_pct=STEP_PCT,
    corruption=CORRUPTION,
    content_id_range=(2, vocab_size),  # skip PAD (0) and MASK (1) in uniform draws
  )
  print(f'  noise schedule: {noiser.T} steps × {noiser.step_pct}% '
        f'(corruption={CORRUPTION})')

  print('\n== dataloader: first batch ==')
  batch = next(iter(loader))
  print(f"  input_ids.shape = {tuple(batch['input_ids'].shape)}")
  print(f"  attention_mask.shape = {tuple(batch['attention_mask'].shape)}")
  for i, ids in enumerate(batch['input_ids']):
    print(f"  [{i}] {decode(ids, itos)!r}")

  staircase_label = ('monotonic' if CORRUPTION == 'mask'
                     else 'non-monotonic random walk')
  print(f'\n== dummy_noiser: {CORRUPTION} forward process on sentence 0 '
        f'({staircase_label}) ==')
  x0 = batch['input_ids']
  torch.manual_seed(0)
  chain = noiser.corrupt_chain(x0)
  for k, xt in enumerate(chain):
    p = k / noiser.T
    print(f'  step {k:>2} (p={p:.2f}):  {decode(xt[0], itos)!r}')

  print('\n== continuous noise schedule (sigma, dsigma) ==')
  for t_val in [0.1, 0.5, 0.9]:
    t = torch.tensor([t_val])
    sigma, dsigma = noiser(t)
    move_chance = 1 - torch.exp(-sigma)
    print(f'  t={t_val:.2f}  sigma={sigma.item():.4f}  '
          f'dsigma={dsigma.item():.4f}  move_chance={move_chance.item():.4f}')

  print('\n== build MaskedDiffusion module ==')
  module = MaskedDiffusion(
    model_config=cfg,
    vocab_size=vocab_size,
    mask_index=MASK_ID,
    noise_schedule=noiser,
  )
  module.q_xt = noiser.q_xt  # use the noiser's corruption operator at train time
  n_backbone = sum(p.numel() for p in module.backbone.parameters())
  print(f'  ok. backbone params: {n_backbone:,}')

  print('\n== one training step (forward + backward) ==')
  if CORRUPTION == 'uniform':
    print("  Skipping: MDLM's SUBS loss is derived for absorbing-state diffusion.")
    print("  With uniform corruption no token equals [MASK], so the carry-over")
    print("  rule forces log p_θ(·|xt) to a delta on xt at every position; the")
    print("  gathered log-prob at x0 is -inf wherever xt != x0, giving non-finite")
    print("  loss. A D3PM-style uniform parameterization would be needed instead.")
    return
  if not torch.cuda.is_available():
    print('  CUDA not available — skipping forward (DiT requires flash_attn).')
    return
  module = module.cuda()
  batch_cuda = {k: v.cuda() for k, v in batch.items()}
  try:
    loss = module._compute_loss(batch_cuda)
    loss.backward()
    print(f'  loss = {loss.item():.4f}  (gradients computed)')
  except Exception as e:
    print(f'  forward failed: {type(e).__name__}: {e}')


if __name__ == '__main__':
  main()
