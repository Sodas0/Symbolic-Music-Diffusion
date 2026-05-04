"""Training entry point for masked-diffusion language modeling with DiT.

The model and loss follow MDLM (Sahoo et al., NeurIPS 2024) with the SUBS
parameterization in continuous time (the paper's main configuration). The
DiT denoising network is provided by `model.py`.

Two pieces are intentionally left as plug-in points:
  * `noise_schedule` — supplies sigma, dsigma = noise(t). Implement
    `NoiseSchedule` to plug in e.g. loglinear / linear / polynomial.
  * the dataloader — produces batches of `{'input_ids': LongTensor[B, L]}`.
    Wire one up in `build_dataloaders` below.

Everything else (forward pass, q_xt masking, SUBS logit transform, ELBO
weighting, optimizer) is taken from mdlm/diffusion.py and trimmed to the
masked-diffusion path only.
"""

import math
from dataclasses import dataclass

import lightning as L
import torch
import torch.nn.functional as F

import model as model_lib


# ---------------------------------------------------------------------------
# Noise schedule — plug in here
# ---------------------------------------------------------------------------

class NoiseSchedule(torch.nn.Module):
  """Override `forward` to return (sigma, dsigma) for t in (0, 1].

  sigma:  total noise / log-snr at time t,           shape [B]
  dsigma: derivative dsigma/dt evaluated at t,       shape [B]
  """

  def forward(self, t: torch.Tensor):  # noqa: D401
    raise NotImplementedError(
      'Plug in a concrete noise schedule (e.g. loglinear).')


# ---------------------------------------------------------------------------
# Masked diffusion Lightning module
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
  lr: float = 3e-4
  beta1: float = 0.9
  beta2: float = 0.999
  eps: float = 1e-8
  weight_decay: float = 0.0
  sampling_eps: float = 1e-3
  antithetic_sampling: bool = True
  time_conditioning: bool = False


class MaskedDiffusion(L.LightningModule):
  """MDLM with SUBS parameterization, continuous time."""

  NEG_INF = -1_000_000.0

  def __init__(
    self,
    model_config: model_lib.ModelConfig,
    vocab_size: int,
    mask_index: int,
    noise_schedule: NoiseSchedule,
    train_config: TrainConfig = TrainConfig(),
  ):
    super().__init__()
    # The noise schedule may have learnable params; save_hyperparameters would
    # try to pickle it, so we skip its serialization here.
    self.save_hyperparameters(ignore=['noise_schedule'])

    self.backbone = model_lib.build_dit(model_config, vocab_size=vocab_size)
    self.noise = noise_schedule
    self.vocab_size = vocab_size
    self.mask_index = mask_index
    self.cfg = train_config

  # ---- forward / SUBS parameterization ------------------------------------

  def _process_sigma(self, sigma):
    if sigma.ndim > 1:
      sigma = sigma.squeeze(-1)
    if not self.cfg.time_conditioning:
      sigma = torch.zeros_like(sigma)
    return sigma

  def _subs_parameterization(self, logits, xt):
    # zero masking: log p(mask) = -inf
    logits[:, :, self.mask_index] += self.NEG_INF
    logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

    # carry-over unmasking: unchanged tokens copy themselves
    unmasked = (xt != self.mask_index)
    logits[unmasked] = self.NEG_INF
    logits[unmasked, xt[unmasked]] = 0
    return logits

  def forward(self, x, sigma):
    """Returns log p_theta(x0 | xt), shape [B, L, V]."""
    sigma = self._process_sigma(sigma)
    with torch.amp.autocast('cuda', dtype=torch.float32):
      logits = self.backbone(x, sigma)
    return self._subs_parameterization(logits, x)

  # ---- forward diffusion (q_xt) -------------------------------------------

  def q_xt(self, x0, move_chance):
    """Replace each token with [MASK] independently with prob `move_chance`.

    This is the standard absorbing-state forward process used by MDLM. Override
    if you need a different forward corruption.
    """
    move = torch.rand(*x0.shape, device=x0.device) < move_chance
    return torch.where(move, self.mask_index, x0)

  # ---- sampling t for the ELBO --------------------------------------------

  def _sample_t(self, n, device):
    eps_t = torch.rand(n, device=device)
    if self.cfg.antithetic_sampling:
      offset = torch.arange(n, device=device) / n
      eps_t = (eps_t / n + offset) % 1
    return (1 - self.cfg.sampling_eps) * eps_t + self.cfg.sampling_eps

  # ---- loss ---------------------------------------------------------------

  def _diffusion_loss(self, x0):
    t = self._sample_t(x0.shape[0], x0.device)
    sigma, dsigma = self.noise(t)
    move_chance = 1 - torch.exp(-sigma[:, None])

    xt = self.q_xt(x0, move_chance)
    log_p = self.forward(xt, sigma[:, None])

    log_p_x0 = torch.gather(log_p, -1, x0[:, :, None]).squeeze(-1)
    return -log_p_x0 * (dsigma / torch.expm1(sigma))[:, None]

  def _compute_loss(self, batch):
    x0 = batch['input_ids']
    attention_mask = batch.get('attention_mask')

    nll = self._diffusion_loss(x0)
    if attention_mask is not None:
      nll = nll * attention_mask
      return nll.sum() / attention_mask.sum()
    return nll.mean()

  # ---- Lightning hooks ----------------------------------------------------

  def training_step(self, batch, batch_idx):
    loss = self._compute_loss(batch)
    self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
    return loss

  def validation_step(self, batch, batch_idx):
    loss = self._compute_loss(batch)
    self.log('val/loss', loss, on_step=False, on_epoch=True,
             prog_bar=True, sync_dist=True)
    return loss

  def configure_optimizers(self):
    params = list(self.backbone.parameters()) + list(self.noise.parameters())
    return torch.optim.AdamW(
      params,
      lr=self.cfg.lr,
      betas=(self.cfg.beta1, self.cfg.beta2),
      eps=self.cfg.eps,
      weight_decay=self.cfg.weight_decay,
    )


# ---------------------------------------------------------------------------
# Dataloader — plug in here
# ---------------------------------------------------------------------------

def build_dataloaders(batch_size: int):
  """Return (train_loader, val_loader). Each batch must be a dict with
  'input_ids' (LongTensor [B, L]) and optionally 'attention_mask' (FloatTensor
  [B, L]). Wire up your dataset here."""
  raise NotImplementedError('Plug in your dataset / dataloader here.')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def train(
  size: str = 'small',
  vocab_size: int = 30_522,
  mask_index: int = 0,
  noise_schedule: NoiseSchedule = None,
  batch_size: int = 32,
  max_steps: int = 1_000_000,
  precision: str = 'bf16',
  devices: int = 1,
):
  if noise_schedule is None:
    raise ValueError('Pass a NoiseSchedule (e.g. loglinear).')

  module = MaskedDiffusion(
    model_config=model_lib.model_config(size),
    vocab_size=vocab_size,
    mask_index=mask_index,
    noise_schedule=noise_schedule,
  )

  train_loader, val_loader = build_dataloaders(batch_size)

  trainer = L.Trainer(
    accelerator='cuda',
    devices=devices,
    max_steps=max_steps,
    precision=precision,
    gradient_clip_val=1.0,
    log_every_n_steps=10,
    val_check_interval=10_000,
  )
  trainer.fit(module, train_loader, val_loader)


if __name__ == '__main__':
  train()
