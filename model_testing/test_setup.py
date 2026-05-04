"""Memorization training run for the micro DiT + MaskedDiffusion stack.

Trains on 5 hardcoded sentences with a continuous linear-rate masked schedule
and prints reconstruction examples every 10% of training. The goal is a
sanity check: the model should drive the loss down and recover the original
sentences from heavily corrupted inputs by the end of training.
"""

from __future__ import annotations

import torch

import model
from mdlm_style_train import MaskedDiffusion, NoiseSchedule, TrainConfig


# ---------------------------------------------------------------------------
# Toy dataset
# ---------------------------------------------------------------------------

SENTENCES = [
  'the quick brown fox jumps over the lazy dog',
  'to be or not to be that is the question',
  'i think therefore i am'
]
#   'all happy families are alike each unhappy family is unhappy',
#   'the only thing we have to fear is fear itself',
# ]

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


class DummyDataset(torch.utils.data.Dataset):
  def __init__(self, sentences, stoi, length):
    self.examples = [encode(s, stoi, length) for s in sentences]

  def __len__(self):
    return len(self.examples)

  def __getitem__(self, idx):
    ids = torch.tensor(self.examples[idx], dtype=torch.long)
    attn = (ids != PAD_ID).float()
    return {'input_ids': ids, 'attention_mask': attn}


# ---------------------------------------------------------------------------
# Noise schedule (continuous linear-rate, pad-aware q_xt)
# ---------------------------------------------------------------------------

class LinearMaskNoiser(NoiseSchedule):
  """p(t) = (1-eps)*t  =>  sigma(t) = -log(1 - p(t)),  dsigma = (1-eps)/(1-p).

  q_xt is pad-aware: PAD positions are never corrupted; non-pad positions are
  replaced with [MASK] independently with probability `move_chance`.
  """

  def __init__(self, eps: float = 1e-3):
    super().__init__()
    self.eps = eps

  def forward(self, t):
    p = (1 - self.eps) * t
    sigma = -torch.log1p(-p)
    dsigma = (1 - self.eps) / (1 - p)
    return sigma, dsigma

  @torch.no_grad()
  def q_xt(self, x0: torch.Tensor, move_chance) -> torch.Tensor:
    move = torch.rand(x0.shape, device=x0.device) < move_chance
    move = move & (x0 != PAD_ID)
    return torch.where(move, torch.full_like(x0, MASK_ID), x0)


class LinearUniformNoiser(LinearMaskNoiser):
  """Same continuous linear-rate schedule as LinearMaskNoiser, but q_xt
  replaces corrupted positions with a uniformly random content token instead
  of [MASK]. PAD (0) and MASK (1) are excluded from the random draw by
  default — only real vocab characters are sampled.

  WARNING: this is NOT compatible with MaskedDiffusion's SUBS loss in
  train.py. SUBS treats any non-[MASK] token in xt as uncorrupted (carry-
  over), so under uniform replacement the loss is -inf wherever xt != x0.
  Use this for visualization or with a D3PM-style parameterization, not the
  training loop in main() below.
  """

  def __init__(self, vocab_size: int, eps: float = 1e-3,
               content_low: int = 2, content_high: int = None):
    super().__init__(eps=eps)
    self.content_low = content_low
    self.content_high = vocab_size if content_high is None else content_high

  @torch.no_grad()
  def q_xt(self, x0: torch.Tensor, move_chance) -> torch.Tensor:
    move = torch.rand(x0.shape, device=x0.device) < move_chance
    move = move & (x0 != PAD_ID)
    rand_tokens = torch.randint(
      self.content_low, self.content_high, x0.shape,
      device=x0.device, dtype=x0.dtype)
    return torch.where(move, rand_tokens, x0)


def install_uniform_parameterization(module, pad_id=PAD_ID):
  """Replace MaskedDiffusion's SUBS carry-over with a plain softmax head.

  SUBS assumes absorbing-state corruption: any non-[MASK] token in xt is
  treated as uncorrupted and the output distribution is hard-clamped to a
  delta on xt at that position. Under uniform replacement no token equals
  [MASK], so SUBS clamps the output to xt everywhere — there's no signal to
  undo the corruption and the gathered loss at corrupted positions blows
  up to NEG_INF.

  This monkey-patch drops the [MASK]-based carry-over: the head normalizes
  the backbone logits over the vocab (with [MASK] forbidden as an output)
  so the model is free to predict any content token at *content* positions.
  PAD positions are still carried over (q_xt never corrupts them), which
  zeros their gradient during training and keeps inference prints clean.
  The SUBS 1/t loss weighting is left as-is.
  """
  def _uniform_parameterization(logits, xt):
    logits[:, :, module.mask_index] += module.NEG_INF
    logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    pad = (xt == pad_id)
    logits[pad] = module.NEG_INF
    logits[pad, xt[pad]] = 0  # xt[pad] is all pad_id; mirrors SUBS pattern
    return logits
  module._subs_parameterization = _uniform_parameterization


# ---------------------------------------------------------------------------
# Inference / printing helpers
# ---------------------------------------------------------------------------

def _flash_attn_status() -> str:
  try:
    __import__('flash_attn')
    return 'real'
  except ImportError:
    return 'missing (using SDPA fallback)'


@torch.no_grad()
def _show_examples(module, noiser, eval_x0, itos, t_values):
  """Run the model on `eval_x0` at several corruption levels and print
  original / corrupted input (with %) / model reconstruction for each."""
  module.eval()
  n = eval_x0.shape[0]
  for k, t_val in enumerate(t_values):
    idx = k % n  # cycle through the dataset
    x0 = eval_x0[idx:idx + 1]

    t = torch.tensor([t_val], device=x0.device)
    sigma, _ = noiser(t)
    move_chance = (1 - torch.exp(-sigma))[:, None]
    xt = noiser.q_xt(x0, move_chance)
    log_p = module(xt, sigma[:, None])
    pred = log_p.argmax(dim=-1)

    n_content = int((x0 != PAD_ID).sum().item())
    n_corrupt = int(((xt != x0) & (x0 != PAD_ID)).sum().item())
    pct = 100.0 * n_corrupt / max(1, n_content)

    print(f'    orig:    {decode(x0[0], itos)!r}')
    print(f'    input:   {decode(xt[0], itos)!r}  '
          f'({pct:.0f}% corrupted, t={t_val:.2f})')
    print(f'    output:  {decode(pred[0], itos)!r}')
    print()
  module.train()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  if device.type == 'cuda':
    print(f'>> Loading model to GPU: {torch.cuda.get_device_name(0)}')
  else:
    print('>> CUDA not available — loading model to CPU (training will be slow)')

  EPOCHS = 300
  SEQ_LEN = 64
  BATCH_SIZE = 1  # one update per example per epoch; ~320 steps total
  T_VALUES = (0.3, 0.5, 0.7)  # one example per print, three corruption levels
  MODEL_SIZE = 'micro'
  LEARNING_RATE = 3e-3

  # Memorization-friendly overrides: drop dropout, enable time conditioning,
  # bump LR. sampling_eps=0.05 caps the SUBS 1/t loss weighting at ~20 (vs.
  # ~1000 with default eps=1e-3) so single batches don't get destabilized by
  # rare near-zero t draws. Grad-clip in the loop guards what's left.
  cfg = model.model_config(MODEL_SIZE, length=SEQ_LEN, dropout=0.0)
  train_cfg = TrainConfig(lr=LEARNING_RATE, time_conditioning=True, sampling_eps=0.05)
  stoi, itos = build_vocab(SENTENCES)
  vocab_size = len(stoi)

  noiser = LinearUniformNoiser(vocab_size) #LinearMaskNoiser()
  module = MaskedDiffusion(
    model_config=cfg,
    vocab_size=vocab_size,
    mask_index=MASK_ID,
    noise_schedule=noiser,
    train_config=train_cfg,
  )
  module.q_xt = noiser.q_xt  # pad-aware corruption operator
  if isinstance(noiser, LinearUniformNoiser):
    install_uniform_parameterization(module)
    print('>> Bypassing SUBS carry-over rule (uniform corruption)')
  n_params = sum(p.numel() for p in module.parameters())
  print(f'>> Model size: {MODEL_SIZE!r}  ({n_params:,} parameters)')

  print('\n== setup ==')
  print(f'  vocab_size={vocab_size}  PAD={PAD_ID}  MASK={MASK_ID}')
  print(f'  model {MODEL_SIZE}: hidden={cfg.hidden_size}  blocks={cfg.n_blocks}  '
        f'heads={cfg.n_heads}  length={cfg.length}')
  print(f'  flash_attn: {_flash_attn_status()}')
  print(f'  epochs={EPOCHS}  batch_size={BATCH_SIZE}  '
        f'examples={len(SENTENCES)}')

  dataset = DummyDataset(SENTENCES, stoi, length=SEQ_LEN)
  loader = torch.utils.data.DataLoader(
    dataset, batch_size=BATCH_SIZE, shuffle=True)

  module = module.to(device)
  optimizer = module.configure_optimizers()

  # Deterministic eval batch: the full dataset, on the selected device.
  eval_x0 = torch.stack(
    [dataset[i]['input_ids'] for i in range(len(dataset))]).to(device)

  print_every = max(1, EPOCHS // 10)

  print('\n== training ==')
  for epoch in range(EPOCHS):
    module.train()
    epoch_loss, n_batches = 0.0, 0
    for batch in loader:
      batch = {k: v.to(device) for k, v in batch.items()}
      loss = module._compute_loss(batch)
      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
      optimizer.step()
      epoch_loss += loss.item()
      n_batches += 1
    epoch_loss /= max(1, n_batches)

    if (epoch + 1) % print_every == 0 or epoch == EPOCHS - 1:
      pct = 100.0 * (epoch + 1) / EPOCHS
      print(f'\n-- epoch {epoch + 1}/{EPOCHS} ({pct:.0f}%)  '
            f'train loss = {epoch_loss:.4f}')
      torch.manual_seed(epoch)  # reproducible corruption per checkpoint
      _show_examples(module, noiser, eval_x0, itos, T_VALUES)


if __name__ == '__main__':
  main()
