
import torch
import model as model_lib

import tokenizer
import dataloader

@dataclass
class TrainConfig:
  epochs: int = 64
  lr: float = 3e-3
  beta1: float = 0.9
  beta2: float = 0.999
  eps: float = 1e-8
  weight_decay: float = 0.0
  sampling_eps: float = 1e-3
  antithetic_sampling: bool = True # Ensures that each batch has a good distribution over samples with different amounts of corruption
  time_conditioning: bool = True
  corruptor = tokenizer.MaskingCorruption


def main(train_config, model_config):
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  if device.type == 'cuda':
    print(f'>> Loading model to GPU: {torch.cuda.get_device_name(0)}')
  else:
    print('>> CUDA not available — loading model to CPU (training will be slow)')
  
  vocab_size = dataloader.VOCAB_SIZE
  
  model = model_lib.DIT(model_config, vocab_size)
  model = model.to(device)

  train_set = "./data/textro/train"
  validation_set = "./data/textro/validation"

  train_loader = dataloader.SymbolicMusicDataloader(
        train_set,
        batch_size=1, # TODO: Change when done testing
        shuffle=True,
        num_workers=0, # TODO: Change when done testing
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=train_config.corruptor,
    )
  
  val_loader = dataloader.SymbolicMusicDataloader(
        validation_set,
        batch_size=1, # TODO: Change when done testing
        shuffle=True,
        num_workers=0, # TODO: Change when done testing
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=train_config.corruptor,
    )

  optimizer = torch.optim.AdamW(
      list(model.parameters()) + list(train_config.corruptor.parameters()), # Noiser often will have no learnable parameters, included just in case a learnable noise schedule is used later
      lr=train_config.lr,
      betas=(train_config.beta1, train_config.beta2),
      eps=train_config.eps,
      weight_decay=train_config.weight_decay
    )

  print("Training...")
  for epoch in range(train_config.epochs):
    model.train()
    epoch_loss, n_batches = 0.0, 0
    for batch in dataloader:

      attn_mask = batch["attention_mask"]
      x = batch["corrupt_ids"]
      y = batch["input_ids"]




if __name__ == '__main__':

  MODEL_SIZE = 'micro' # micro for testing
  train_config = TrainConfig()

  model_config = None
  if MODEL_SIZE not in model_lib.PRESETS:
    # Create custom config, not implimented
    None
  else:
    model_config = model_lib.PRESETS(MODEL_SIZE)

  main(train_config, model_config)