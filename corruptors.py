import tokenizer
import dataloader

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset



def MaskingCorruption(batch, attention_masks, mask_ids, pad_id):
    batch_size = batch.shape[0]

    corruption_amounts = np.random.rand(batch_size)

    token_count = attention_masks.sum(dim = 1)

    num_to_corrupt = torch.ceil(corruption_amounts*token_count)

    torch.stack([torch.randperm(token_count) for _ in range(batch_size)])

    return "Not yet implimented"


def UniformCorruption(batch):
    None
    #TODO


def HarmonyCorruption(batch,harmonic_content):
    #TODO
    # Given vector of chord/scale ids, corrupt based on harmonic distance. 
    pass


def IntervalCorruption(batch,attention_masks,bias="near"):
    # TODO
    # Corrupt based on "intervalic" distance with either near intervals {bias = near} 
    # or far intervals {bias = "far"}
    # 
    # I assumine batch, attention_masks are B x T
    #
    category_starts = torch.tensor(
        [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
         tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1],
        device=batch.device,
    )
    category_maxs = torch.tensor(
        [tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
         tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1],
        device=batch.device,
    )
    # Ignore all masked ids (pads)
    # TODO WHAT IS AN EFFICIENT WAY TO SAMPLE FROM DIFFERENT NON-PAD LENGTH IDs?
    # randomly (uniform)sample t from T (0-1)
    t_scaled = torch.randint(1,11)
    t = t_scaled/10
    # randomly sample t ids per batch element
    num_samples = batch.size(1)//t_scaled
    rand_ids = torch.randint(0,batch.size(1),size=(num_samples)) # note that I sample the same IDs from each batch, rather than randomly along each batch item. 
    # rand_ids = torch.randint(0,batch.shape(1),size=(batch.size(0),num_samples)) # I think this is the alternate version
    rand_ids = torch.sort(rand_ids,dim=-1)
    # split batch into pitch, velo, duration, time_shit based on sampled ids
    #pitch ids

    

    # for each type of id, randomly sample than many shifts from saved distributions
    # replace! 
    pass


def DiscreteGaussianCorruption(batch, attention_masks):
    batch_size = batch.shape[0]

    # hyperparameter: gaussian_standard_deviations
    # for each item in the batch, this holds a collection of 4 standard deviations
    # each value is randomly chosen from between 0 and [num_tokens_for_attribute].
    # Ie. for pitch, this would be between 0 and ((tokenizer.VELOCITY_IDS_START - 1) - (tokenizer.PITCH_IDS_START + 1))
    # These values will be used to parameterize each of the gaussians for each catagory
    # later on.
    # (constructed below, once `category_starts` / `category_maxs` exist, since
    # `num_tokens_for_attribute` is just `category_maxs - category_starts`.)

    # For each sequence in the batch, create 4 masks: 1 for each attribute
    # - mask 1: pitch (values between 1 and 129)
    # - mask 2: velocity (values between 130 and 258)
    # - mask 3: duration (values between 259 and 365)
    # - mask 4: time shift (values between 366 and 473)
    # (These values can be derived from tokenizer.[attribute]_IDS_START) instead of hard-coded
    #
    # Vectorized: classify each token into a category id in {0,1,2,3} via
    # torch.bucketize over the per-category low ids. category_starts uses
    # tokenizer.<CAT>_IDS_START + 1 (i.e. the first real token of each
    # category, skipping the per-category mask token) so mask tokens land
    # outside their assigned [start, max] window and get treated like PAD --
    # passed through unchanged. Bound tables live on `batch.device` to avoid
    # host->device copies in the training hot path.
    category_starts = torch.tensor(
        [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
         tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1],
        device=batch.device,
    )
    category_maxs = torch.tensor(
        [tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
         tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1],
        device=batch.device,
    )
    # right=True maps id x to the largest i with category_starts[i] <= x.
    # Tokens outside any window (PAD, mask ids, OOV) land in a neighbouring
    # bucket and are filtered out by `valid` below.
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    # gather per-position bounds once; reused for both `valid` and the clamp.
    min_bounds = category_starts[cat_idx]  # shape: [batch_size, seq_len]
    max_bounds = category_maxs[cat_idx]    # shape: [batch_size, seq_len]
    # only tokens that are non-PAD AND inside their assigned [min, max] window
    # get corrupted. This automatically skips the 4 mask token ids (each sits
    # one below its category's `min`).
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)  # shape: [batch_size, seq_len], dtype: bool

    # Build the per-(sample, category) std deviations described by the
    # `gaussian_standard_deviations` comment at the top of the function: one
    # uniform draw in [0, num_tokens_for_attribute) per (sample, category)
    # pair, where the per-category upper bound is just the size of the
    # corruptable id range, i.e. `category_maxs - category_starts`.
    # Note: torch.rand is uniform sampling
    gaussian_standard_deviations = (
        torch.rand(batch_size, category_starts.numel(), device=batch.device)
        * (category_maxs - category_starts).float()
    )  # shape: [batch_size, 4]

    # Sample from a gaussian at every position in the sequence, then we scale each 
    # sample by the std for the catagory of that position.
    # Later we will also discard mask and pad tokens by only applying where "valid"
    per_position_std = torch.gather(gaussian_standard_deviations, dim=1, index=cat_idx)  # shape: [batch_size, seq_len]
    samples = torch.randn(batch.shape, device=batch.device) * per_position_std

    # Round each gaussian sample to the nearest integer.
    rounded = torch.round(samples).long()
    # zero out samples on PAD / out-of-vocab / mask positions so they neither
    # shift tokens nor contribute to the per-category sums
    rounded = torch.where(valid, rounded, torch.zeros_like(rounded))

    # Add one of these gaussian samples to each mask index, thus increasing/decreasing the
    # token id by the gaussian sample's value. However, we also prevent the token from chaning
    # catagories via a min and max possible value for each token based on type (which can be infered
    # based on what mask is being used). The min value for each catagory is as follows:
    # pitch min = tokenizer.PITCH_IDS_START + 1 (we don't allow it to select the mask token, thus the +1)
    # Similarly for the other catagrories: [catagory] min = [catagory]_IDS_START + 1
    # The max values can be similarly infered, ie. max val for pitch = VELOCITY_IDS_START - 1
    # For time shift, the max value is simply the end of the vocabulary.
    #
    # Vectorized clamp: bounds were already gathered above (and used for
    # `valid`), so this is one fused clamp + where instead of a per-category
    # loop. Mask tokens are non-`valid`, so `corrupt_batch` keeps the original
    # value at those positions.
    shifted = torch.clamp(batch + rounded, min=min_bounds, max=max_bounds)
    corrupt_batch = torch.where(valid, shifted, batch)

    # For each catagory we track sum(|change actually applied|) per sample --
    # i.e. the post-clamp absolute delta, not the raw sampled noise. At a
    # category boundary the clamp can shrink the magnitude of the change (e.g.
    # noise of -10 on a token sitting 3 above its category min produces
    # |delta| = 3, not 10), so this reports the change the model actually
    # observes. PAD / mask / OOV positions contribute |delta| = 0 because
    # corrupt_batch == batch there. One fused scatter_add along the seq dim,
    # keyed by each token's category id.
    applied_abs_delta = (corrupt_batch - batch).abs()
    abs_delta_sums = torch.zeros(
        batch_size, category_starts.numel(), dtype=torch.long, device=batch.device,
    )
    abs_delta_sums.scatter_add_(dim=1, index=cat_idx, src=applied_abs_delta)  # shape: [batch_size, 4]

    # Normalize the std deviations to [0, 1) before returning. This way these can be used
    # as t values for feeding the model.
    normalized_gaussian_standard_deviations = (
        gaussian_standard_deviations / (category_maxs - category_starts).float()
    )

    # Finally, we return:
    #   - corrupt_batch:                the batch with rounded gaussian noise applied
    #   - abs_delta_sums:               sum of |change actually applied| per (sample, category)
    #   - gaussian_standard_deviations: per-(sample, category) std used for the noise,
    #                                   normalized to [0, 1) by dividing by category width
    return corrupt_batch, abs_delta_sums, normalized_gaussian_standard_deviations


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dataset = dataloader.SymbolicMusicDataset("./data/textro/test")
    loader = DataLoader(
        dataset,
        batch_size=5,
        shuffle=True,
        num_workers=0,
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
    )
    batch = next(iter(loader))
    print(batch['input_ids'], batch['attention_mask'].shape)
    print(batch['input_ids'].shape, batch['attention_mask'].shape)

    # ----- DiscreteGaussianCorruption smoke test ------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    corrupt_batch, abs_delta_sums, gaussian_stds = DiscreteGaussianCorruption(
        input_ids, attention_mask
    )
    print(f"\nDiscreteGaussianCorruption (device={device})")
    print(f"  corrupt_batch:  shape={tuple(corrupt_batch.shape)} dtype={corrupt_batch.dtype} on {corrupt_batch.device}")
    print(f"  abs_delta_sums: shape={tuple(abs_delta_sums.shape)} dtype={abs_delta_sums.dtype} on {abs_delta_sums.device}")
    print(f"  gaussian_stds:  shape={tuple(gaussian_stds.shape)} dtype={gaussian_stds.dtype} on {gaussian_stds.device}")

    # PAD positions must remain untouched.
    pad_positions = attention_mask == 0
    pad_ok = torch.equal(corrupt_batch[pad_positions], input_ids[pad_positions])

    # Every (non-PAD) token must remain inside its original category band, and
    # the corruption must never produce a per-category mask token.
    bands = [
        ("pitch",      tokenizer.PITCH_IDS_START + 1,      tokenizer.VELOCITY_IDS_START - 1),
        ("velocity",   tokenizer.VELOCITY_IDS_START + 1,   tokenizer.DURATION_IDS_START - 1),
        ("duration",   tokenizer.DURATION_IDS_START + 1,   tokenizer.TIME_SHIFT_IDS_START - 1),
        ("time_shift", tokenizer.TIME_SHIFT_IDS_START + 1, tokenizer.VOCAB_SIZE - 1),
    ]
    real = attention_mask == 1
    for name, lo, hi in bands:
        in_band_orig = real & (input_ids >= lo) & (input_ids <= hi)
        if in_band_orig.any():
            seg = corrupt_batch[in_band_orig]
            stayed = bool(((seg >= lo) & (seg <= hi)).all().item())
            print(f"  {name:10s} stayed in [{lo},{hi}]: {stayed}  (n={int(in_band_orig.sum())})")

    leaked = any(bool((corrupt_batch == m).any().item()) for m in tokenizer.MASK_IDs)
    print(f"  PAD preserved: {pad_ok}   mask-id leaked into output: {leaked}")
    print(f"  gaussian_stds (rows=samples, cols=pitch/vel/dur/ts):\n{gaussian_stds}")
    print(f"  abs_delta_sums (rows=samples, cols=pitch/vel/dur/ts):\n{abs_delta_sums}")

    # Accounting check: sum(|input - corrupted|) over all positions must equal
    # the sum of abs_delta_sums returned by the function (both measure the
    # same quantity at different aggregation granularities).
    abs_diff_sum = (input_ids - corrupt_batch).abs().sum().item()
    delta_total  = abs_delta_sums.sum().item()
    print(f"  sum |input - corrupted|:    {abs_diff_sum}")
    print(f"  sum abs_delta_sums:         {delta_total}")
    print(f"  reconcile (must be equal):  {abs_diff_sum == delta_total}")
    assert abs_diff_sum == delta_total, (
        f"abs_delta_sums mismatch: |input-corrupt| sum {abs_diff_sum} "
        f"!= abs_delta_sums.sum() {delta_total}"
    )

    # Correlation check: per (sample, category), a larger std should drive a
    # larger |delta| sum -- E[|delta_sum| | std] is roughly proportional to
    # std (linearly so before clamping, sublinear at the edges of the
    # category). Flatten both [batch_size, 4] tables and compute Pearson r.
    stds_flat   = gaussian_stds.flatten().float()
    deltas_flat = abs_delta_sums.flatten().float()
    corr = torch.corrcoef(torch.stack([stds_flat, deltas_flat]))[0, 1].item()
    print(f"  Pearson(std, |delta_sum|) over {stds_flat.numel()} (sample, cat) pairs: {corr:.3f}")
    assert corr > 0.5, (
        f"expected strongly positive correlation between std and |delta_sum|, "
        f"got r={corr:.3f}"
    )

