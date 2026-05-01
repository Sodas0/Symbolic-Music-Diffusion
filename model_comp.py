"""Verify our DiT (model.py) is byte-for-byte the same as the upstream MDLM DiT.

Builds both networks at the same size preset, then checks:
  1. Identical module tree (every named_module path + class name).
  2. Identical parameter set: names, shapes, dtypes.
  3. Identical parameter values when both are seeded the same.
  4. (CUDA only) Identical forward output on the same input.

Run:
    python model_comp.py --size small --vocab 30522
"""

import argparse
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


def _try_import(*paths) -> bool:
  try:
    for p in paths:
      __import__(p)
    return True
  except ImportError:
    return False


def _install_flash_attn_stub():
  """Use real flash_attn if installed; otherwise install a stub so module
  construction works on CPU. Both DiTs only call flash_attn inside forward(),
  so the architectural checks (which don't run forward) work either way."""
  if _try_import('flash_attn',
                 'flash_attn.layers.rotary',
                 'flash_attn.flash_attn_interface'):
    return False

  def _unavailable(*_a, **_k):
    raise RuntimeError('flash_attn is not installed; forward pass unavailable.')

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
  return True  # stub installed


_FLASH_ATTN_STUBBED = _install_flash_attn_stub()


def _install_misc_stubs():
  """Upstream mdlm/models/dit.py imports omegaconf and huggingface_hub at
  module load. Neither is exercised when we build a DIT from a SimpleNamespace
  config, so we stub them if absent."""
  try:
    import omegaconf  # noqa: F401
  except Exception:
    om = types.ModuleType('omegaconf')
    class _OmegaConf:
      @staticmethod
      def create(x): return x
    om.OmegaConf = _OmegaConf
    sys.modules['omegaconf'] = om

  try:
    import huggingface_hub  # noqa: F401
  except Exception:
    hh = types.ModuleType('huggingface_hub')
    class _PyTorchModelHubMixin: pass
    hh.PyTorchModelHubMixin = _PyTorchModelHubMixin
    sys.modules['huggingface_hub'] = hh


_install_misc_stubs()

import torch  # noqa: E402

import model as ours  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent
MDLM_DIT_PATH = REPO_ROOT / 'mdlm' / 'models' / 'dit.py'


def _load_upstream_dit():
  """Import mdlm/models/dit.py without triggering mdlm/models/__init__.py
  (which pulls in mamba_ssm and other heavy deps)."""
  spec = importlib.util.spec_from_file_location('mdlm_dit', MDLM_DIT_PATH)
  mod = importlib.util.module_from_spec(spec)
  sys.modules['mdlm_dit'] = mod
  spec.loader.exec_module(mod)
  return mod.DIT


def _make_config(size: str):
  """Build the nested config object both DITs expect (`config.model.X`)."""
  cfg = ours.model_config(size)
  return SimpleNamespace(model=cfg)


def _build(seed: int, size: str, vocab_size: int):
  config = _make_config(size)
  UpstreamDIT = _load_upstream_dit()

  torch.manual_seed(seed)
  ours_model = ours.DIT(config, vocab_size=vocab_size)

  torch.manual_seed(seed)
  upstream_model = UpstreamDIT(config, vocab_size=vocab_size)

  return ours_model, upstream_model


def compare_module_tree(a, b) -> list[str]:
  diffs = []
  a_tree = [(n, type(m).__name__) for n, m in a.named_modules()]
  b_tree = [(n, type(m).__name__) for n, m in b.named_modules()]
  if a_tree != b_tree:
    only_a = set(a_tree) - set(b_tree)
    only_b = set(b_tree) - set(a_tree)
    if only_a:
      diffs.append(f'modules only in ours: {sorted(only_a)}')
    if only_b:
      diffs.append(f'modules only in upstream: {sorted(only_b)}')
  return diffs


def compare_parameters(a, b) -> list[str]:
  diffs = []
  a_params = dict(a.named_parameters())
  b_params = dict(b.named_parameters())

  if set(a_params) != set(b_params):
    diffs.append(f'param names differ: '
                 f'only ours={set(a_params) - set(b_params)}, '
                 f'only upstream={set(b_params) - set(a_params)}')
    return diffs

  for name in a_params:
    pa, pb = a_params[name], b_params[name]
    if pa.shape != pb.shape:
      diffs.append(f'{name}: shape {tuple(pa.shape)} vs {tuple(pb.shape)}')
    elif pa.dtype != pb.dtype:
      diffs.append(f'{name}: dtype {pa.dtype} vs {pb.dtype}')
    elif not torch.equal(pa, pb):
      max_abs = (pa - pb).abs().max().item()
      diffs.append(f'{name}: values differ (max |Δ| = {max_abs:.3e})')
  return diffs


def compare_buffers(a, b) -> list[str]:
  diffs = []
  a_buf = dict(a.named_buffers())
  b_buf = dict(b.named_buffers())
  if set(a_buf) != set(b_buf):
    diffs.append(f'buffer names differ: '
                 f'only ours={set(a_buf) - set(b_buf)}, '
                 f'only upstream={set(b_buf) - set(a_buf)}')
    return diffs
  for name in a_buf:
    if a_buf[name].shape != b_buf[name].shape:
      diffs.append(f'{name}: shape {tuple(a_buf[name].shape)} vs '
                   f'{tuple(b_buf[name].shape)}')
    elif not torch.equal(a_buf[name], b_buf[name]):
      diffs.append(f'{name}: buffer values differ')
  return diffs


def compare_forward(ours_model, upstream_model, vocab_size, seq_len) -> list[str]:
  if _FLASH_ATTN_STUBBED:
    return ['(skipped — flash_attn not installed)']
  if not torch.cuda.is_available():
    return ['(skipped — flash_attn requires CUDA)']
  diffs = []
  device = torch.device('cuda')
  ours_model = ours_model.to(device).eval()
  upstream_model = upstream_model.to(device).eval()

  torch.manual_seed(0)
  x = torch.randint(0, vocab_size, (2, seq_len), device=device)
  sigma = torch.rand(2, device=device)

  with torch.no_grad():
    out_a = ours_model(x, sigma)
    out_b = upstream_model(x, sigma)

  if out_a.shape != out_b.shape:
    diffs.append(f'output shape: {tuple(out_a.shape)} vs {tuple(out_b.shape)}')
  elif not torch.equal(out_a, out_b):
    max_abs = (out_a - out_b).abs().max().item()
    diffs.append(f'output values differ (max |Δ| = {max_abs:.3e})')
  return diffs


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--size', default='small',
                      choices=['micro', 'tiny', 'small', 'medium'])
  parser.add_argument('--vocab', type=int, default=30522)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--seq-len', type=int, default=128)
  args = parser.parse_args()

  print(f'Building both models @ size={args.size}, vocab={args.vocab}, seed={args.seed}')
  ours_model, upstream_model = _build(args.seed, args.size, args.vocab)

  ours_n = sum(p.numel() for p in ours_model.parameters())
  up_n   = sum(p.numel() for p in upstream_model.parameters())
  print(f'  ours params:     {ours_n:,}')
  print(f'  upstream params: {up_n:,}')

  checks = [
    ('module tree', compare_module_tree(ours_model, upstream_model)),
    ('parameters',  compare_parameters(ours_model, upstream_model)),
    ('buffers',     compare_buffers(ours_model, upstream_model)),
    ('forward',     compare_forward(ours_model, upstream_model,
                                    args.vocab, args.seq_len)),
  ]

  any_diff = False
  for label, diffs in checks:
    if not diffs:
      print(f'  [ok]   {label}')
    elif len(diffs) == 1 and diffs[0].startswith('(skipped'):
      print(f'  [skip] {label} {diffs[0]}')
    else:
      any_diff = True
      print(f'  [FAIL] {label}')
      for d in diffs:
        print(f'         - {d}')

  if any_diff:
    sys.exit(1)
  print('\nAll architectural checks passed: the two DITs are identical.')


if __name__ == '__main__':
  main()
