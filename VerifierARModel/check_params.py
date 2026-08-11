"""Parameter counter for the TransformerLM defined in TransformerLM.py.

Given values for vocab_size, dim, depth, n_heads and max_len, this script builds
the model and prints how many parameters it has.

Any of the five inputs may instead be given as a range with an increment, and the
script will build the model (and print the parameter count) for every value in that
range. A range is written as [start, stop, step] and is inclusive of both ends, e.g.

    python check_params.py --dim [100,700,100]

checks dim = 100, 200, 300, 400, 500, 600, 700. If more than one input is given as a
range, the script sweeps the full grid (cartesian product) of the swept values.

Accepted spec forms (brackets optional, comma or colon separated):
    704                single value
    [100,700,100]      start=100, stop=700, step=100
    100:700:100        same as above
    [128,512]          start=128, stop=512, step=1

Note: max_len only sizes the (non-persistent) RoPE cache buffer, so changing it does
not change the parameter count -- it is still accepted for completeness.
"""

import argparse
import itertools
import os
import re
import sys

import torch

# Make sure we can import TransformerLM whether or not this dir is on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TransformerLM import TransformerLM

# The five knobs of TransformerLM, in the order they appear in its signature.
PARAM_NAMES = ["vocab_size", "dim", "depth", "n_heads", "max_len"]

# Defaults: model defaults from TransformerLM.__init__, plus a project-appropriate
# vocab size (override with --vocab_size for the text/tiktoken configuration).
DEFAULTS = {
    "vocab_size": 474,
    "dim": 512,
    "depth": 8,
    "n_heads": 8,
    "max_len": 1024,
}


def parse_spec(spec, name):
    """Parse a single CLI value into a sorted list of ints.

    A bare number -> [n]. A [start, stop, step] (or start:stop:step) -> the inclusive
    range start, start+step, ..., up to and including stop. A two-element form uses a
    step of 1.
    """
    s = spec.strip().strip("[]() ")
    parts = [p for p in re.split(r"[,:]", s) if p.strip() != ""]
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        raise SystemExit(f"Could not parse --{name} value {spec!r}: expected integers.")

    if len(nums) == 1:
        return nums

    if len(nums) == 2:
        start, stop, step = nums[0], nums[1], 1
    elif len(nums) == 3:
        start, stop, step = nums
    else:
        raise SystemExit(
            f"--{name} range {spec!r} has too many values; use [start,stop,step]."
        )

    if step <= 0:
        raise SystemExit(f"--{name} step must be positive (got {step}).")
    if stop < start:
        raise SystemExit(f"--{name} stop ({stop}) is less than start ({start}).")

    values = list(range(start, stop + 1, step))
    if not values:
        raise SystemExit(f"--{name} range {spec!r} produced no values.")
    return values


def count_params(vocab_size, dim, depth, n_heads, max_len):
    """Build the model on CPU and return (total, non_embedding) parameter counts.

    Returns (None, None) with an error string if the config is invalid (e.g. dim not
    divisible by n_heads, or an odd RoPE head_dim).
    """
    try:
        model = TransformerLM(
            vocab_size=vocab_size,
            dim=dim,
            depth=depth,
            n_heads=n_heads,
            max_len=max_len,
        )
    except Exception as exc:  # invalid geometry -> report instead of crashing the sweep
        return None, None, f"{type(exc).__name__}: {exc}"

    total = sum(p.numel() for p in model.parameters())
    embed = model.tok_emb.weight.numel()
    del model
    return total, total - embed, None


def fmt(n):
    return f"{n:,} ({n / 1e6:.2f}M)"


def main():
    ap = argparse.ArgumentParser(
        description="Count TransformerLM parameters for given values or ranges.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="A range is [start,stop,step], inclusive, e.g. --dim [100,700,100].",
    )
    for name in PARAM_NAMES:
        ap.add_argument(
            f"--{name}",
            default=str(DEFAULTS[name]),
            help=f"single value or [start,stop,step] range (default: {DEFAULTS[name]})",
        )
    args = ap.parse_args()

    # Resolve each knob into a list of values to try.
    values = {name: parse_spec(getattr(args, name), name) for name in PARAM_NAMES}
    swept = [name for name in PARAM_NAMES if len(values[name]) > 1]

    print("Base configuration:")
    for name in PARAM_NAMES:
        if name in swept:
            print(f"  {name:<11}= sweep {values[name][0]}..{values[name][-1]} "
                  f"({len(values[name])} values)")
        else:
            print(f"  {name:<11}= {values[name][0]}")
    print()

    if max((len(values[n]) for n in PARAM_NAMES), default=1) == 1:
        # Single configuration -> one line.
        total, non_embed, err = count_params(**{n: values[n][0] for n in PARAM_NAMES})
        if err:
            raise SystemExit(f"Failed to build model: {err}")
        print(f"Total parameters:         {fmt(total)}")
        print(f"Non-embedding parameters: {fmt(non_embed)}")
        return

    # Sweep: cartesian product over every knob (only swept ones vary).
    columns = swept + ["total_params", "non_embedding"]
    widths = {c: max(len(c), 14) for c in columns}

    header = "  ".join(c.rjust(widths[c]) for c in columns)
    print(header)
    print("-" * len(header))

    for combo in itertools.product(*(values[n] for n in PARAM_NAMES)):
        cfg = dict(zip(PARAM_NAMES, combo))
        total, non_embed, err = count_params(**cfg)

        row = [str(cfg[n]).rjust(widths[n]) for n in swept]
        if err:
            row.append("ERROR".rjust(widths["total_params"]))
            row.append(err)
        else:
            row.append(f"{total:,}".rjust(widths["total_params"]))
            row.append(f"{non_embed:,}".rjust(widths["non_embedding"]))
        print("  ".join(row))


if __name__ == "__main__":
    main()
