
import argparse
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import model as model_lib
import tokenizer
import dataloader
import corruptors
import gaussian_corruptors
import mistake_sim_corruptors

try:
  import wandb
  _WANDB_AVAILABLE = True
except ImportError:
  _WANDB_AVAILABLE = False

# ---------------------------------------------------------------------------
# Wandb config — fill these in before running
# ---------------------------------------------------------------------------
WANDB_PROJECT = "symbolic-music-diffusion"
WANDB_ENTITY  = "symbolic-music-diffusion"
USE_WANDB     = True               # set False to disable logging entirely

@dataclass
class TrainConfig:
  epochs: int = 64
  batch_size: int = 128 # ~~ 26-28GB of VRAM
  lr: float = 3e-4
  beta1: float = 0.9
  beta2: float = 0.999
  eps: float = 1e-8
  weight_decay: float = 0.0
  sampling_eps: float = 1e-3
  antithetic_sampling: bool = True # Ensures that each batch has a good distribution over samples with different amounts of corruption
  time_conditioning: bool = True
  # ---- Memory / throughput knobs -----------------------------------------
  # Gradient accumulation: run `accum_steps` micro-batches of size `batch_size`,
  # summing their gradients, and only step the optimizer once. This simulates
  # an effective batch of `batch_size * accum_steps` without the memory cost
  # of that batch. Set accum_steps=1 to disable (original behavior).
  accum_steps: int = 4
  # AMP (Automatic Mixed Precision): run matmuls/linears in bf16 (half the bytes,
  # 2-4x faster on Ampere+) while keeping numerically sensitive ops (norms, loss
  # accumulation) in fp32. Auto-falls back to fp32 on CPU or pre-Ampere GPUs.
  # bf16 has fp32's exponent range, so no GradScaler is needed (unlike fp16).
  use_amp: bool = True
  # Gradient checkpointing: don't cache transformer block activations during forward;
  # recompute them during backward. Massive activation-memory savings (~O(n_blocks) ->
  # ~O(1)) at the cost of one extra forward pass per step (~+33% wall time).
  gradient_checkpointing: bool = True
  # Data augmentation (train loader only): per-sequence pitch shift, velocity
  # shift, and time dilation applied to the clean input before corruption. See
  # dataloader.augment_batch. `augment` is the master toggle; the three
  # per-augmentation flags select which are active (edit them here or via the
  # --no_*_aug CLI flags). All enabled by default. The active set is recorded
  # in wandb and appended to the checkpoint filename as e.g. `augs=pvt`.
  augment: bool = True
  augment_pitch: bool = True
  augment_velocity: bool = True
  augment_time: bool = True
  # ------------------------------------------------------------------------
  # staticmethod prevents Python's descriptor protocol from turning class-attribute functions into
  # bound methods. Without it, `train_config.corruptor` evaluates to a method bound to train_config,
  # so callers get train_config silently injected as a hidden first argument.
  corruptor = staticmethod(gaussian_corruptors.GaussianCorruptionDenseBase)
  corruptor_variant = None
  corruptor_sub_variant = None


def _corruptor_run_label(train_config):
  """Build a path- and wandb-safe label combining the corruptor name with the
  optional variant and sub-variant (joined by '_', only non-None parts
  included). Used for save_dir and the wandb run name so each run's
  configuration is visible from the filesystem and the wandb sidebar."""
  parts = [train_config.corruptor.__name__]
  if train_config.corruptor_variant is not None:
    parts.append(train_config.corruptor_variant)
  if train_config.corruptor_sub_variant is not None:
    parts.append(train_config.corruptor_sub_variant)
  return "_".join(parts)


def _augment_flags(train_config):
  """(pitch, velocity, time) booleans -- each augmentation is active only when
  the master `augment` toggle AND its own per-augmentation flag are True."""
  on = train_config.augment
  return (on and train_config.augment_pitch,
          on and train_config.augment_velocity,
          on and train_config.augment_time)


def _augment_opts(train_config):
  """The dict forwarded to dataloader.augment_batch: maps the three
  per-augmentation flags to augment_batch's kwarg names."""
  p, v, t = _augment_flags(train_config)
  return {"pitch_shift": p, "velocity_shift": v, "time_dilation": t}


def _augment_tag(train_config):
  """Compact label of the ACTIVE augmentations for wandb + checkpoint names:
  'augs=pvt' (pitch/velocity/time), 'augs=pt', 'augs=none', etc."""
  p, v, t = _augment_flags(train_config)
  chars = ("p" if p else "") + ("v" if v else "") + ("t" if t else "")
  return f"augs={chars or 'none'}"


def main(train_config, model_config, model_size,
         train_set="./data/aria-packed/train.npy",
         validation_set="./data/aria-packed/validation.npy",
         resume_from=None):
  print(">> main(): entered; detecting device ...", flush=True)
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  if device.type == 'cuda':
    print(f'>> Loading model to GPU: {torch.cuda.get_device_name(0)}')
  else:
    print('>> CUDA not available — loading model to CPU (training will be slow)')

  # ---- Wandb init ----------------------------------------------------------
  log = USE_WANDB and _WANDB_AVAILABLE
  if log:
    wandb.init(
      project = WANDB_PROJECT,
      entity  = WANDB_ENTITY,
      name    = f"{model_size}_{_corruptor_run_label(train_config)}",
      config  = {
        "model_size":             model_size,
        "corruptor":              train_config.corruptor.__name__,
        "corruptor_variant":      train_config.corruptor_variant,
        "corruptor_sub_variant":  train_config.corruptor_sub_variant,
        "resume_from":            resume_from,
        "hidden_size":   model_config.hidden_size,
        "n_blocks":      model_config.n_blocks,
        "n_heads":       model_config.n_heads,
        "cond_groups":   model_config.cond_groups,
        "cond_global":   model_config.cond_global,
        "epochs":        train_config.epochs,
        "batch_size":    train_config.batch_size,
        "accum_steps":   train_config.accum_steps,
        "effective_batch": train_config.batch_size * train_config.accum_steps,
        "lr":            train_config.lr,
        "weight_decay":  train_config.weight_decay,
        "use_amp":       train_config.use_amp,
        "gradient_checkpointing": train_config.gradient_checkpointing,
        "augment":          train_config.augment,
        "augment_pitch":    _augment_flags(train_config)[0],
        "augment_velocity": _augment_flags(train_config)[1],
        "augment_time":     _augment_flags(train_config)[2],
        "augment_tag":      _augment_tag(train_config),
        "vocab_size":    tokenizer.VOCAB_SIZE,
        # mistake-sim corruption hyper-parameters (file-level constants in
        # mistake_sim_corruptors.py); logged only when they apply.
        **({"insertion_rate_cap": mistake_sim_corruptors.INSERTION_RATE_CAP,
            "deletion_rate_cap":  mistake_sim_corruptors.DELETION_RATE_CAP,
            "distribution_slope": mistake_sim_corruptors.DISTRIBUTION_SLOPE}
           if train_config.corruptor is mistake_sim_corruptors.MistakeSimCorruptionV1
           else {}),
      },
    )
    print(f">> wandb: {wandb.run.url}")
  elif USE_WANDB and not _WANDB_AVAILABLE:
    print(">> wandb not installed — skipping logging. Run: pip install wandb")
  
  vocab_size = dataloader.VOCAB_SIZE

  # DIT internally accesses config.model.* (legacy from upstream's multi-section OmegaConf config).
  # Wrap the bare ModelConfig in a one-slot namespace to satisfy that.
  model = model_lib.DIT(SimpleNamespace(model=model_config), vocab_size)
  model = model.to(device)

  # ---- Resume from checkpoint (optional) ----------------------------------
  # Load weights from a previously saved checkpoint before training. Checkpoints
  # are saved as a bare model.state_dict() (see torch.save below), so we load
  # straight into the model. NOTE: optimizer moments are NOT restored (they were
  # never saved) -- AdamW re-warms its first/second-moment estimates over the
  # first handful of steps, and there is no LR-schedule state to lose since the
  # LR is constant. The start epoch is parsed from the `epoch=N` in the filename
  # so the epoch counter, wandb steps, and freshly saved checkpoint names
  # continue from N+1 (rather than overwriting the earlier run's early epochs);
  # if the name can't be parsed we fall back to starting the counter at 0.
  start_epoch = 0
  if resume_from:
    ckpt_path = Path(resume_from)
    print(f">> Resume: loading checkpoint from {ckpt_path} ...", flush=True)
    if not ckpt_path.is_file():
      raise FileNotFoundError(f"--resume_from checkpoint not found: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device)
    print(f">> Resume: checkpoint read ({len(state_dict)} tensors); loading into model ...", flush=True)
    model.load_state_dict(state_dict)
    print(f">> Resume: model weights loaded from {ckpt_path}", flush=True)
    m = re.search(r'epoch=(\d+)', ckpt_path.name)
    if m:
      start_epoch = int(m.group(1)) + 1
      print(f">> Continuing training at epoch {start_epoch} (parsed from checkpoint filename)")
    else:
      print(">> Could not parse 'epoch=N' from checkpoint filename; starting epoch counter at 0")
    if start_epoch >= train_config.epochs:
      print(f">> WARNING: start_epoch ({start_epoch}) >= epochs ({train_config.epochs}); "
            f"no epochs will run. Increase --epochs to train further.")

  # ---- Gradient checkpointing ---------------------------------------------
  # Tell the DIT to wrap each transformer block call in torch.utils.checkpoint,
  # which discards block activations after forward and recomputes them on
  # backward. Only takes effect while model.training is True.
  model.gradient_checkpointing = train_config.gradient_checkpointing
  if train_config.gradient_checkpointing:
    print(">> Gradient checkpointing: ON  (recomputes block forwards on backward; ~+33% time, big memory win)")

  # ---- AMP setup ----------------------------------------------------------
  # Use bf16 autocast only if (a) the user asked for it, (b) we're on CUDA, and
  # (c) the GPU actually supports bf16 (Ampere/sm_80 and newer). bf16 doesn't
  # underflow gradients the way fp16 does, so we skip torch.amp.GradScaler.
  use_amp = (
      train_config.use_amp
      and device.type == 'cuda'
      and torch.cuda.is_bf16_supported()
  )
  amp_dtype = torch.bfloat16 if use_amp else torch.float32
  if use_amp:
    print(">> AMP: ON  (bf16 autocast — matmuls run in bf16, sensitive ops stay fp32)")
  else:
    print(">> AMP: OFF (fp32 throughout — CPU, pre-Ampere GPU, or disabled by config)")

  # ---- Effective batch report --------------------------------------------
  eff_bs = train_config.batch_size * train_config.accum_steps
  print(f">> batch_size={train_config.batch_size}  accum_steps={train_config.accum_steps}  "
        f"effective_batch={eff_bs}")

  train_dataset = dataloader.SymbolicMusicDataset(train_set)
  val_dataset   = dataloader.SymbolicMusicDataset(validation_set)

  # Data augmentation is TRAINING-ONLY: on for the train loader, off for val
  # (validation must score the un-augmented data). The master `augment` toggle
  # plus the three per-augmentation flags select which are active; _augment_opts
  # maps them to augment_batch's kwargs.
  augment_opts = _augment_opts(train_config)
  if train_config.augment and any(augment_opts.values()):
    print(f">> Data augmentation: ON  [{_augment_tag(train_config)}]  "
          f"(pitch={augment_opts['pitch_shift']} velocity={augment_opts['velocity_shift']} "
          f"time={augment_opts['time_dilation']}; train only)")
  else:
    print(">> Data augmentation: OFF")
  train_loader = dataloader.SymbolicMusicDataloader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=train_config.corruptor,
        corruptor_variant=train_config.corruptor_variant,
        corruptor_sub_variant=train_config.corruptor_sub_variant,
        augment=train_config.augment,
        augment_opts=augment_opts,
        device=device,   # augment + corrupt on the GPU, not CPU
    )

  val_loader = dataloader.SymbolicMusicDataloader(
        val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=4,
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=train_config.corruptor,
        corruptor_variant=train_config.corruptor_variant,
        corruptor_sub_variant=train_config.corruptor_sub_variant,
        augment=False,   # never augment validation data
        device=device,   # corrupt on the GPU, not CPU
    )

  # The corruptor is a plain function with no learnable params; nothing to add to the optimizer.
  # If a learnable noise schedule shows up later, give it a Module wrapper and re-include here.
  optimizer = torch.optim.AdamW(
      model.parameters(),
      lr=train_config.lr,
      betas=(train_config.beta1, train_config.beta2),
      eps=train_config.eps,
      weight_decay=train_config.weight_decay
    )

  print("Training...")
  global_step = 0  # counts optimizer steps (not micro-batches)
  for epoch in range(start_epoch, train_config.epochs):
    model.train()
    epoch_loss, epoch_tokens = 0.0, 0
    # We zero grads once before the accumulation window opens, then again after every
    # optimizer.step(); during the window, .backward() *adds* to existing gradients.
    optimizer.zero_grad()
    n_micro = 0  # number of micro-batches seen this epoch; drives the accum window
    for batch in train_loader:

      x         = batch["corrupt_ids"].to(device)
      y         = batch["original_ids"].to(device)  # corruptor-defined target (pass-through of input_ids for current corruptors)
      attn_mask = batch["attention_mask"].to(device)
      t_vals    = batch["t_vals"].to(device)
      pred_mask = batch["prediction_mask"]
      if pred_mask is not None:
        pred_mask = pred_mask.to(device)

      # AMP: under this context, eligible ops (Linear / matmul / SDPA / GELU / ...) run
      # in bf16 and produce bf16 activations -- about half the memory and noticeably
      # faster on Ampere+ tensor cores. Loss accumulation and the LayerNorm/rotary
      # blocks inside model.py keep their own `enabled=False` scopes so they stay fp32.
      with torch.amp.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
        # For absorbing state prediction_mask should be 1 on masked tokens and 0 elsewhere.
        # Gaussian corruption perturbs every non-PAD position, so score everything and pass prediction_mask=None.
        # If removing catagory-specific corruption values, then t_vals should have dimension 1 and the model config needs to be adjusted to reflect that
        logits = model(indices=x, sigma=t_vals, attention_mask=attn_mask, prediction_mask=pred_mask)

        # Cross-entropy at every (b, s); reduction='none' so we can mask PAD before averaging.
        # The model's wrong-category logits are -inf so they vanish in softmax; PAD positions get a
        # one-hot at PAD_ID and naturally contribute zero CE, but we still mask to make "loss per
        # real token" the reported number rather than "loss averaged over the padded grid."
        B, S, V = logits.shape
        loss_per_pos = F.cross_entropy(
            logits.reshape(-1, V),
            y.reshape(-1),
            reduction='none',
        ).reshape(B, S)
        # Numerator and denominator use the same predicted-position mask (the
        # ignore_index equivalent). Copy-through positions (prediction_mask==0)
        # contribute exactly 0 CE anyway when target == input, but masking the
        # numerator too guarantees a target that disagrees with its forced
        # copy-through input can never inject inf into the loss.
        pred_positions = attn_mask if pred_mask is None else (attn_mask*pred_mask)
        n_tokens_predicted = pred_positions.sum().clamp(min=1)
        loss = (loss_per_pos * pred_positions).sum() / n_tokens_predicted

      # Gradient accumulation: dividing by accum_steps makes the *sum* of the per-microbatch
      # gradients match (approximately) the gradient of one big batch of size
      # batch_size*accum_steps. The approximation is exact when every micro-batch has the
      # same number of real (non-PAD) tokens, which holds here because seq_len is fixed and
      # the train loader uses drop_last=True.
      (loss / train_config.accum_steps).backward()

      epoch_loss   += loss.item() * n_tokens_predicted.item()
      epoch_tokens += n_tokens_predicted.item()
      n_micro += 1

      # Step + zero only once per `accum_steps` micro-batches. Until then the gradients
      # for each micro-batch accumulate inside the .grad tensors.
      if n_micro % train_config.accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        global_step += 1

    # End-of-epoch flush: if the epoch ended part-way through an accumulation window
    # (e.g. accum_steps doesn't evenly divide the number of batches), step on the partial
    # window so those gradients aren't silently discarded going into the next epoch.
    if n_micro % train_config.accum_steps != 0:
      optimizer.step()
      optimizer.zero_grad()

    train_loss = epoch_loss / max(epoch_tokens, 1)

    # Validation: same loss, no grad, model.eval() for dropout off.
    # Also run under autocast so val numerics match training and we get the speed/memory win.
    # (Gradient checkpointing is automatically inert here because it gates on `self.training`.)
    model.eval()
    val_loss_sum, val_tokens = 0.0, 0
    with torch.no_grad(), torch.amp.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
      for batch in val_loader:
        x         = batch["corrupt_ids"].to(device)
        y         = batch["original_ids"].to(device)  # corruptor-defined target (pass-through of input_ids for current corruptors)
        attn_mask = batch["attention_mask"].to(device)
        t_vals    = batch["t_vals"].to(device)
        pred_mask = batch["prediction_mask"]
        if pred_mask is not None: 
          pred_mask = pred_mask.to(device)

        logits = model(indices=x, sigma=t_vals, attention_mask=attn_mask, prediction_mask=pred_mask)
        B, S, V = logits.shape
        loss_per_pos = F.cross_entropy(
            logits.reshape(-1, V),
            y.reshape(-1),
            reduction='none',
        ).reshape(B, S)
        # Same predicted-position masking as the training loss (see comment there).
        pred_positions = attn_mask if pred_mask is None else (attn_mask*pred_mask)
        n_tokens_predicted = pred_positions.sum().clamp(min=1)

        val_loss_sum += (loss_per_pos * pred_positions).sum().item()
        val_tokens   += n_tokens_predicted.item()

    val_loss = val_loss_sum / max(val_tokens, 1)
    print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
    if log:
      wandb.log({
        "epoch":       epoch,
        "train/loss":  train_loss,
        "val/loss":    val_loss,
        "lr":          optimizer.param_groups[0]['lr'],
        "epoch_steps": global_step,
      }, step=epoch)

    # Save model after each epoch. Path: ./saved_models/<size>/<corruptor[_variant[_sub_variant]]>/DIT_epoch=N_val=L_augs=pvt.pt
    # `train_config.corruptor.__name__` works because staticmethod unwraps to the bare function on access.
    # Mistake-sim checkpoints additionally embed the corruption hyper-parameters
    # (_icap=..._dcap=..._slope=...) in the filename; the test scripts parse the
    # name and warn if the current file-level constants don't match. The
    # `_augs=...` suffix records which data augmentations were active in training;
    # test.py parses it back (see _detect_augment) to re-apply the SAME augmentation
    # by default at eval, so the eval distribution / confusion matrices span the
    # full usable note range the model was trained on (--no_augment to disable).
    save_dir = Path(f"./saved_models/{model_size}/{_corruptor_run_label(train_config)}")
    save_dir.mkdir(parents=True, exist_ok=True)
    hp_suffix = (mistake_sim_corruptors.hyperparam_suffix()
                 if train_config.corruptor is mistake_sim_corruptors.MistakeSimCorruptionV1
                 else "")
    aug_suffix = f"_{_augment_tag(train_config)}"
    save_path = save_dir / f"DIT_epoch={epoch}_val={val_loss:.4f}{hp_suffix}{aug_suffix}.pt"
    torch.save(model.state_dict(), save_path)

  if log:
    wandb.finish()


_CORRUPTORS = {
  'GaussianCorruptionDenseBase':  gaussian_corruptors.GaussianCorruptionDenseBase,
  'OGDiscreteGaussianCorruption': gaussian_corruptors.OGDiscreteGaussianCorruption,
  'D3PMGaussianCorruption':       gaussian_corruptors.D3PMGaussianCorruption,
  'MaskingCorruption':            corruptors.MaskingCorruption,
  'UniformCorruption':            corruptors.UniformCorruption,
  'MistakeSimCorruptionV1':       mistake_sim_corruptors.MistakeSimCorruptionV1,
  'MistakeSimCorruptionV2':       mistake_sim_corruptors.MistakeSimCorruptionV2,
}

if __name__ == '__main__':
  # Fires as soon as the (slow, NFS-bound) imports at the top of the file finish,
  # so an empty log means "still importing / never launched" rather than "crashed
  # silently". flush=True guarantees it lands even without `python -u`.
  print(">> train.py: imports loaded, parsing arguments ...", flush=True)
  parser = argparse.ArgumentParser(description='Train the Symbolic Music Diffusion model.')
  parser.add_argument('--model_size',    type=str,   default='small', # normally tiny
                      choices=list(model_lib.PRESETS.keys()),
                      help='Model preset size (default: tiny)')
  parser.add_argument('--corruptor',     type=str,   default='GaussianCorruptionDenseBase',
                      choices=list(_CORRUPTORS.keys()),
                      help='Corruption method (default: GaussianCorruptionDenseBase)')
  parser.add_argument('--corruptor_variant', type=str, default=None,
                      help='Optional corruptor variant; forwarded as variant=... when set '
                           '(e.g. D1, D2 for GaussianCorruptionDenseBase). Default: None.')
  parser.add_argument('--corruptor_sub_variant', type=str, default=None,
                      help='Optional corruptor sub-variant; forwarded as match=... when set '
                           '(e.g. mask, uniform for D2; mask, uniform for D3PMGaussianCorruption '
                           'to H-match its schedule -- leave unset for D3PM linear-beta). '
                           'For MistakeSimCorruptionV1 this defaults to "linear_transition" '
                           '(reparametrizes the substitution schedule so P(transition) ~= t_val) '
                           'when left unset; pass mask/uniform to H-match the schedule instead. '
                           'Note: do NOT set --corruptor_variant for D3PMGaussianCorruption '
                           '(it has no variant arg). Default: None.')
  parser.add_argument('--epochs',        type=int,   default=TrainConfig.epochs)
  parser.add_argument('--batch_size',    type=int,   default=TrainConfig.batch_size)
  parser.add_argument('--lr',            type=float, default=TrainConfig.lr)
  parser.add_argument('--weight_decay',  type=float, default=TrainConfig.weight_decay)
  parser.add_argument('--accum_steps',   type=int,   default=TrainConfig.accum_steps)
  parser.add_argument('--no_amp',              action='store_true',
                      help='Disable AMP (bf16); forces fp32 throughout')
  parser.add_argument('--no_grad_checkpoint',  action='store_true',
                      help='Disable gradient checkpointing (uses more VRAM, slightly faster)')
  parser.add_argument('--no_wandb',            action='store_true',
                      help='Disable wandb logging even if USE_WANDB=True')
  parser.add_argument('--no_augment',          action='store_true',
                      help='Disable ALL training-time data augmentation. Augmentation '
                           'is ON by default (all three below active).')
  parser.add_argument('--no_pitch_aug',        action='store_true',
                      help='Disable only the pitch-shift augmentation.')
  parser.add_argument('--no_velocity_aug',     action='store_true',
                      help='Disable only the velocity-shift augmentation.')
  parser.add_argument('--no_time_aug',         action='store_true',
                      help='Disable only the time-dilation augmentation.')
  parser.add_argument('--train_set', type=str, default="./data/aria-packed/train.npy",
                      help='Training data: packed .npy or a folder of token .txt files '
                           '(default: ./data/aria-packed/train.npy)')
  parser.add_argument('--val_set',   type=str, default="./data/aria-packed/validation.npy",
                      help='Validation data: packed .npy or a folder of token .txt files '
                           '(default: ./data/aria-packed/validation.npy)')
  parser.add_argument('--resume_from', type=str, default=None,
                      help='Path to a saved checkpoint (.pt, a bare model.state_dict()) to load '
                           'before training. Model weights are restored; optimizer moments are '
                           'NOT (they are not saved). The epoch counter continues from the '
                           'epoch=N parsed from the filename, so give --epochs a value larger '
                           'than N to train further. Default: None (train from scratch).')
  args = parser.parse_args()
  print(f">> train.py: args parsed — model_size={args.model_size} corruptor={args.corruptor} "
        f"epochs={args.epochs} resume_from={args.resume_from}", flush=True)

  train_config = TrainConfig(
    epochs               = args.epochs,
    batch_size           = args.batch_size,
    lr                   = args.lr,
    weight_decay         = args.weight_decay,
    accum_steps          = args.accum_steps,
    use_amp              = not args.no_amp,
    gradient_checkpointing = not args.no_grad_checkpoint,
    augment              = not args.no_augment,
    augment_pitch        = not args.no_pitch_aug,
    augment_velocity     = not args.no_velocity_aug,
    augment_time         = not args.no_time_aug,
  )
  train_config.corruptor = _CORRUPTORS[args.corruptor]
  train_config.corruptor_variant = args.corruptor_variant
  train_config.corruptor_sub_variant = args.corruptor_sub_variant
  # MistakeSimCorruptionV1 now defaults its substitution schedule to the
  # linear-transition reparametrization (match="linear_transition", so
  # P(transition) ~= t_val) whenever no sub-variant is given -- this replaces the
  # old raw linear-beta (match=None) schedule as the mistake-sim default. Pass
  # --corruptor_sub_variant {mask,uniform} to H-match instead. Set before main()
  # so the checkpoint label / wandb run pick up the "_linear_transition" tag.
  # Other corruptors keep their match=None default and are unaffected.
  if (train_config.corruptor is mistake_sim_corruptors.MistakeSimCorruptionV1
      and train_config.corruptor_sub_variant is None):
    train_config.corruptor_sub_variant = "linear_transition"

  if args.no_wandb:
    USE_WANDB = False

  # corrupt_dims comes from the corruptor itself: each corruptor declares how
  # many t_val dimensions it conditions on via its `corruption_dimensions`
  # attribute (4 for the per-category kernels, 6 for mistake-sim, which adds
  # insertion/deletion rates). `replace` returns a copy so the shared PRESETS
  # entry is never mutated.
  _cond_groups, _cond_global = train_config.corruptor.corruption_dimensions
  model_config = replace(model_lib.PRESETS[args.model_size],
                         cond_groups=_cond_groups, cond_global=_cond_global)
  main(train_config, model_config, args.model_size,
       train_set=args.train_set, validation_set=args.val_set,
       resume_from=args.resume_from)
