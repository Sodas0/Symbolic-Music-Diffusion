
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import model as model_lib
import tokenizer
import dataloader
import corruptors

@dataclass
class TrainConfig:
  epochs: int = 128
  lr: float = 3e-3
  beta1: float = 0.9
  beta2: float = 0.999
  eps: float = 1e-8
  weight_decay: float = 0.001
  sampling_eps: float = 1e-3
  antithetic_sampling: bool = True # Ensures that each batch has a good distribution over samples with different amounts of corruption
  time_conditioning: bool = True
  # staticmethod prevents Python's descriptor protocol from turning class-attribute functions into
  # bound methods. Without it, `train_config.corruptor` evaluates to a method bound to train_config,
  # so callers get train_config silently injected as a hidden first argument.
  corruptor = staticmethod(corruptors.DiscreteGaussianCorruption)


def main(train_config, model_config, model_size):
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  if device.type == 'cuda':
    print(f'>> Loading model to GPU: {torch.cuda.get_device_name(0)}')
  else:
    print('>> CUDA not available — loading model to CPU (training will be slow)')
  
  vocab_size = dataloader.VOCAB_SIZE

  # DIT internally accesses config.model.* (legacy from upstream's multi-section OmegaConf config).
  # Wrap the bare ModelConfig in a one-slot namespace to satisfy that.
  model = model_lib.DIT(SimpleNamespace(model=model_config), vocab_size)
  model = model.to(device)

  train_set = "./data/textro/train"
  validation_set = "./data/textro/validation"

  train_dataset = dataloader.SymbolicMusicDataset(train_set)
  val_dataset   = dataloader.SymbolicMusicDataset(validation_set)

  train_loader = dataloader.SymbolicMusicDataloader(
        train_dataset,
        batch_size=128, # TODO: Change when done testing
        shuffle=True,
        num_workers=4, # TODO: Change when done testing
        drop_last=True, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=train_config.corruptor,
    )

  val_loader = dataloader.SymbolicMusicDataloader(
        val_dataset,
        batch_size=128, # TODO: Change when done testing
        shuffle=False,
        num_workers=4, # TODO: Change when done testing
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=train_config.corruptor,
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
  for epoch in range(train_config.epochs):
    model.train()
    epoch_loss, epoch_tokens = 0.0, 0
    for batch in train_loader:

      x         = batch["corrupt_ids"].to(device)
      y         = batch["input_ids"].to(device)
      attn_mask = batch["attention_mask"].to(device)
      t_vals    = batch["t_vals"].to(device)

      # For absorbing state prediction_mask should be 1 on masked tokens and 0 elsewhere.
      # Gaussian corruption perturbs every non-PAD position, so score everything and pass prediction_mask=None.
      # If removing catagory-specific corruption values, then t_vals should have dimension 1 and the model config needs to be adjusted to reflect that
      logits = model(indices=x, sigma=t_vals, attention_mask=attn_mask, prediction_mask=None)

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
      n_tokens = attn_mask.sum().clamp(min=1)
      loss = (loss_per_pos * attn_mask).sum() / n_tokens

      optimizer.zero_grad()
      loss.backward()
      optimizer.step()

      epoch_loss   += loss.item() * n_tokens.item()
      epoch_tokens += n_tokens.item()

    train_loss = epoch_loss / max(epoch_tokens, 1)

    # Validation: same loss, no grad, model.eval() for dropout off.
    model.eval()
    val_loss_sum, val_tokens = 0.0, 0
    with torch.no_grad():
      for batch in val_loader:
        x         = batch["corrupt_ids"].to(device)
        y         = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        t_vals    = batch["t_vals"].to(device)

        logits = model(indices=x, sigma=t_vals, attention_mask=attn_mask, prediction_mask=None)
        B, S, V = logits.shape
        loss_per_pos = F.cross_entropy(
            logits.reshape(-1, V),
            y.reshape(-1),
            reduction='none',
        ).reshape(B, S)
        n_tokens = attn_mask.sum().clamp(min=1)
        val_loss_sum += (loss_per_pos * attn_mask).sum().item()
        val_tokens   += n_tokens.item()

    val_loss = val_loss_sum / max(val_tokens, 1)
    print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    # Save model after each epoch. Path: ./saved_models/<size>/<corruptor>/DIT_epoch=N_val=L.pt
    # `train_config.corruptor.__name__` works because staticmethod unwraps to the bare function on access.
    save_dir = Path(f"./saved_models/{model_size}/{train_config.corruptor.__name__}") 
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"DIT_epoch={epoch}_val={val_loss:.4f}.pt"
    torch.save(model.state_dict(), save_path)

      
if __name__ == '__main__':

  MODEL_SIZE = 'micro' # micro for testing
  train_config = TrainConfig()

  model_config = None
  if MODEL_SIZE not in model_lib.PRESETS:
    # Create custom config, not implimented
    None
  else:
    model_config = model_lib.PRESETS[MODEL_SIZE]

  main(train_config, model_config, MODEL_SIZE)
