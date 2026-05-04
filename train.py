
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


def main(train_config, model_config):
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  if device.type == 'cuda':
    print(f'>> Loading model to GPU: {torch.cuda.get_device_name(0)}')
  else:
    print('>> CUDA not available — loading model to CPU (training will be slow)')

  SEQ_LEN = 64
  BATCH_SIZE = 1 # 1 for testing
  T_VALUES = (0.3, 0.5, 0.7)  # corruption levels to show
  MODEL_SIZE = 'micro' # micro for testing

  noiser = None # TODO
  
  vocab_size = dataloader.VOCAB_SIZE
  
  model = model_lib.DIT(model_config, vocab_size)
  model = model.to(device)

  dataloader = None # TODO
  optimizer = torch.optim.AdamW(
      list(model.parameters()) + list(noiser.parameters()), # Noiser often will have no learnable parameters, included just in case a learnable noise schedule is used later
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
      # TODO: Training loop
      None


if __name__ == '__main__':
  train_config = TrainConfig()

  model_config = None
  if MODEL_SIZE not in model_lib.PRESETS:
    # Create custom config, not implimented
    None
  else:
    model_config = model.PRESETS(MODEL_SIZE)

  main(train_config, model_config)