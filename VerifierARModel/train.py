"""Train the autoregressive verifier LM (TransformerLM) on the symbolic-music
token data, for later use as a perplexity scorer.

This model is trained purely as a causal language model over clean (data-
augmented) token sequences. At eval time its per-token perplexity is used to
compare diffusion-model outputs, corrupted inputs, and original files on a
common likelihood scale.

Design notes
------------
* Data + augmentation are shared with the diffusion trainer: we reuse
  `dataloader.SymbolicMusicDataset` / `SymbolicMusicDataloader` and the same
  `augment_batch` pitch/velocity/time-dilation augmentations, so the AR model
  sees the exact same training distribution the diffusion models do.
* `SymbolicMusicDataloader` couples augmentation with a corruptor. The AR model
  does NOT use corruption, so we pass the diffusion default corruptor purely to
  satisfy the dataloader and read the *augmented, un-corrupted* `input_ids` it
  yields (identical to the clean target the pass-through corruptors produce).
* Model hyper-parameters are inherited from `check_params.DEFAULTS`
  (dim/depth/n_heads/max_len); the vocab size is taken from the shared
  `tokenizer` (VOCAB_SIZE), so this stays in lock-step with the diffusion models.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# --- Make both the repo root (tokenizer/dataloader/corruptors) and this dir
#     (TransformerLM/check_params) importable regardless of the CWD. ---
THIS_DIR  = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tokenizer                      # shared music tokenizer (VOCAB_SIZE = 474)
import dataloader                     # SymbolicMusicDataset / SymbolicMusicDataloader / augment_batch
import gaussian_corruptors            # source of the (output-ignored) pass-through corruptor
from TransformerLM import TransformerLM
from check_params import DEFAULTS     # dim / depth / n_heads / max_len chosen via check_params.py

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Log to the SAME wandb project/entity as the diffusion runs; name this run
# "trainARModel" so it is easy to find alongside the diffusion sweeps.
WANDB_PROJECT  = "symbolic-music-diffusion"
WANDB_ENTITY   = "symbolic-music-diffusion"
WANDB_RUN_NAME = "trainARModel"
USE_WANDB      = True

# Data lives under <repo>/data/textro/{train,validation}; anchored to the repo
# root so the script runs from any working directory. Checkpoints go under
# ./VerifierARModel/saved_models (next to this file), one per epoch.
TRAIN_DIR = REPO_ROOT / "data" / "textro" / "train"
VAL_DIR   = REPO_ROOT / "data" / "textro" / "validation"
SAVE_DIR  = THIS_DIR / "saved_models"

DEFAULT_EPOCHS       = 64
DEFAULT_BATCH_SIZE   = 128
DEFAULT_LR           = 3e-4
DEFAULT_WEIGHT_DECAY = 0.1
DEFAULT_NUM_WORKERS  = 4

# The AR verifier is a plain causal LM, so corruption is irrelevant to it. We
# still must hand SymbolicMusicDataloader a corruptor; the diffusion default is
# pass-through for `input_ids`, which is all we read. Its (variant/match) kwargs
# are left unset so it is called exactly as `corruptor(input_ids, attn)`.
PASS_THROUGH_CORRUPTOR = gaussian_corruptors.GaussianCorruptionDenseBase

# Augmentations to match the diffusion trainer (train only; validation is clean).
AUGMENT_OPTS = {"pitch_shift": True, "velocity_shift": True, "time_dilation": True}


def build_model(device):
    """Instantiate TransformerLM with the check_params.py defaults, taking the
    vocab size from the shared diffusion tokenizer."""
    model = TransformerLM(
        vocab_size=tokenizer.VOCAB_SIZE,
        dim=DEFAULTS["dim"],
        depth=DEFAULTS["depth"],
        n_heads=DEFAULTS["n_heads"],
        max_len=DEFAULTS["max_len"],
    )
    return model.to(device)


def make_optimizer(model, lr, weight_decay):
    """AdamW with the standard GPT weight-decay split: decay the 2-D weight
    matrices, exclude norms/biases and the (tied) token embedding."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "tok_emb" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def make_scheduler(optimizer, total_steps, warmup_steps, min_factor=0.1):
    """Linear warmup then cosine decay down to `min_factor` * base lr."""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def lm_loss(model, seq, attn):
    """Causal next-token cross-entropy, averaged over real (non-PAD) targets.

    `seq` is [B, S] token ids; `attn` is [B, S] with 1.0 at real tokens and 0.0
    at PAD. Returns (mean_loss, n_real_target_tokens). PAD sits at the tail and,
    under causal attention, never leaks into real positions; masking the targets
    keeps PAD out of the reported per-token loss/perplexity.
    """
    inp = seq[:, :-1]
    tgt = seq[:, 1:]
    tgt_mask = attn[:, 1:]                       # 1.0 at real target tokens
    logits = model(inp)                          # [B, S-1, V]
    B, S, V = logits.shape
    loss_per = F.cross_entropy(
        logits.reshape(-1, V), tgt.reshape(-1), reduction="none"
    ).reshape(B, S)
    n_tok = tgt_mask.sum().clamp(min=1)
    loss = (loss_per * tgt_mask).sum() / n_tok
    return loss, n_tok


def make_loader(source, batch_size, num_workers, *, train, device):
    """Build a SymbolicMusicDataloader over a folder of .txt token files (or a
    packed .npy). Augmentation is on for train, off for validation."""
    dataset = dataloader.SymbolicMusicDataset(str(source))
    return dataloader.SymbolicMusicDataloader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=train,                         # keep val complete; drop the ragged train tail
        pin_memory=torch.cuda.is_available(),
        corruptor=PASS_THROUGH_CORRUPTOR,        # output ignored; we read augmented input_ids
        augment=train,
        augment_opts=(AUGMENT_OPTS if train else None),
        device=device,                           # augment on the compute device
    )


def evaluate(model, loader, device, amp_dtype, use_amp):
    """Mean per-token CE over a loader (no grad)."""
    model.eval()
    loss_sum, tok_sum = 0.0, 0
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        for batch in loader:
            seq  = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            loss, n_tok = lm_loss(model, seq, attn)
            loss_sum += loss.item() * n_tok.item()
            tok_sum  += n_tok.item()
    return loss_sum / max(tok_sum, 1)


def main():
    parser = argparse.ArgumentParser(description="Train the AR verifier LM for perplexity scoring.")
    parser.add_argument("--epochs",       type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size",   type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr",           type=float, default=DEFAULT_LR)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--num_workers",  type=int,   default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--train_dir",    type=str,   default=str(TRAIN_DIR))
    parser.add_argument("--val_dir",      type=str,   default=str(VAL_DIR))
    parser.add_argument("--save_dir",     type=str,   default=str(SAVE_DIR))
    parser.add_argument("--no_wandb",     action="store_true", help="Disable wandb logging.")
    parser.add_argument("--no_augment",   action="store_true", help="Disable training-time augmentation.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f">> Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(">> CUDA not available — training on CPU (slow).")

    if args.no_augment:
        AUGMENT_OPTS.update(pitch_shift=False, velocity_shift=False, time_dilation=False)

    # ---- AMP: bf16 autocast on Ampere+ GPUs; fp32 elsewhere (no GradScaler needed). ----
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    print(f">> AMP: {'ON (bf16)' if use_amp else 'OFF (fp32)'}")

    # ---- Model ----
    model = build_model(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f">> Model: dim={DEFAULTS['dim']} depth={DEFAULTS['depth']} n_heads={DEFAULTS['n_heads']} "
          f"max_len={DEFAULTS['max_len']} vocab={tokenizer.VOCAB_SIZE}  ({n_params/1e6:.2f}M params)")

    # ---- Data ----
    train_loader = make_loader(args.train_dir, args.batch_size, args.num_workers, train=True,  device=device)
    val_dir = Path(args.val_dir)
    val_loader = (make_loader(val_dir, args.batch_size, args.num_workers, train=False, device=device)
                  if val_dir.exists() else None)
    aug_on = args.no_augment is False and any(AUGMENT_OPTS.values())
    print(f">> Train: {len(train_loader.dataset)} seqs from {args.train_dir}  (augment={'ON' if aug_on else 'OFF'})")
    if val_loader is not None:
        print(f">> Val:   {len(val_loader.dataset)} seqs from {args.val_dir}")
    else:
        print(f">> Val:   (none found at {args.val_dir}; skipping validation)")

    # ---- Optimizer + schedule ----
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(1000, max(1, total_steps // 20))
    scheduler = make_scheduler(optimizer, total_steps, warmup_steps)
    print(f">> {steps_per_epoch} steps/epoch × {args.epochs} epochs = {total_steps} steps "
          f"(warmup {warmup_steps})")

    # ---- wandb ----
    log = USE_WANDB and _WANDB_AVAILABLE and not args.no_wandb
    if log:
        wandb.init(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=WANDB_RUN_NAME,
            config={
                "model": "TransformerLM (AR verifier)",
                "dim": DEFAULTS["dim"], "depth": DEFAULTS["depth"],
                "n_heads": DEFAULTS["n_heads"], "max_len": DEFAULTS["max_len"],
                "vocab_size": tokenizer.VOCAB_SIZE, "n_params": n_params,
                "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                "weight_decay": args.weight_decay, "augment": aug_on,
                "dataset": "textro/train", "use_amp": use_amp,
            },
        )
        print(f">> wandb: {wandb.run.url}")
    elif USE_WANDB and not _WANDB_AVAILABLE and not args.no_wandb:
        print(">> wandb not installed — skipping logging. Run: pip install wandb")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- Train loop ----
    print("Training...")
    for epoch in range(args.epochs):
        model.train()
        run_loss, run_tok = 0.0, 0
        for batch in train_loader:
            seq  = batch["input_ids"].to(device)          # augmented clean ids [B, 1024]
            attn = batch["attention_mask"].to(device)     # [B, 1024]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, n_tok = lm_loss(model, seq, attn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            run_loss += loss.item() * n_tok.item()
            run_tok  += n_tok.item()

        train_loss = run_loss / max(run_tok, 1)
        val_loss = (evaluate(model, val_loader, device, amp_dtype, use_amp)
                    if val_loader is not None else float("nan"))

        train_ppl = math.exp(min(train_loss, 20))
        val_ppl   = math.exp(min(val_loss, 20)) if val_loader is not None else float("nan")
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f} (ppl {train_ppl:.2f})  "
              f"val_loss={val_loss:.4f} (ppl {val_ppl:.2f})")
        if log:
            wandb.log({
                "epoch": epoch,
                "train/loss": train_loss, "train/ppl": train_ppl,
                "val/loss": val_loss,     "val/ppl": val_ppl,
                "lr": optimizer.param_groups[0]["lr"],
            }, step=epoch)

        # ---- Per-epoch checkpoint (atomic write to avoid truncated saves) ----
        ckpt = {
            "model": model.state_dict(),
            "model_config": {
                "vocab_size": tokenizer.VOCAB_SIZE,
                "dim": DEFAULTS["dim"], "depth": DEFAULTS["depth"],
                "n_heads": DEFAULTS["n_heads"], "max_len": DEFAULTS["max_len"],
            },
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        final = save_dir / f"ARLM_epoch={epoch}_val={val_loss:.4f}.pt"
        tmp = final.with_name(final.name + ".tmp")
        torch.save(ckpt, tmp)
        os.replace(tmp, final)

    if log:
        wandb.finish()
    print(">> Done.")


if __name__ == "__main__":
    main()
