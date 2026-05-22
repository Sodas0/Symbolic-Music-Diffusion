import tokenizer
import dataloader

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from harmony import log_weighting,melodic_distance_weighting


def OldMaskingCorruption(batch, attention_masks, mask_ids, corruption_amounts):
    batch_size = batch.shape[0]

    # sum the attn mask along the sequence dimension. PAD positions are 0, real tokens are 1, so 
    # this gives number of non PAD tokens per seq. shape: [batch_size]
    token_count = attention_masks.sum(dim = 1)
    num_to_corrupt = torch.ceil(corruption_amounts*token_count)

    shuffled = [torch.randperm(int(token_count[i]), device=batch.device) for i in range(batch_size)]
    num_to_corrupt = num_to_corrupt.long()

    corrupt_batch = batch.clone() # use a copy of the batch and modify selected positions in place.
    corruption_mask = torch.zeros_like(batch, dtype=torch.bool) # Not sure if we need bool or 0/1.
    mask_ids_tensor = torch.tensor(mask_ids, device=batch.device)

    for i in range(batch_size):
        indices = shuffled[i][:num_to_corrupt[i]]
        attr_types = indices % 4 # 0=pitch, 1=vel, 2=duration, 3=timeshift ## Maybe need to make this more robust.
        corrupt_batch[i, indices] = mask_ids_tensor[attr_types]
        corruption_mask[i, indices] = True

    return corrupt_batch, corruption_mask  # return corruption mask to restrict loss to positions taht are actually masked.


def MaskingCorruption(batch, attention_masks):
    # Replaces a per-(sample, category) Bernoulli-sampled fraction of tokens
    # with that category's <MASK> token. Same flow as UniformCorruption, except
    # the replacement is deterministic: a flipped pitch position always becomes
    # <pMASK>, a flipped velocity position always becomes <vMASK>, etc. The
    # returned corruption_mask is the bool [B, S] tensor of flipped positions
    # and is meant to be passed directly into DIT.forward as `prediction_mask`,
    # so the model copies through unmasked positions and only predicts where
    # we actually replaced tokens.
    batch_size = batch.shape[0]

    # Same category bookkeeping as Uniform / Gaussian.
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
    # Per-category <MASK> token ids. Each mask token sits exactly one below
    # its category's first real id, i.e. category_starts[c] - 1. Listed
    # explicitly here for readability and to match `tokenizer.MASK_IDs`.
    mask_ids = torch.tensor(
        [tokenizer.PITCH_IDS_START, tokenizer.VELOCITY_IDS_START,
         tokenizer.DURATION_IDS_START, tokenizer.TIME_SHIFT_IDS_START],
        device=batch.device,
    )

    # Per-position category id + validity mask. Same as Uniform / Gaussian:
    # bucketize lands PAD / mask / OOV tokens outside any window, so `valid`
    # excludes them from being selected as a source position.
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    min_bounds = category_starts[cat_idx]  # shape: [batch_size, seq_len]
    max_bounds = category_maxs[cat_idx]    # shape: [batch_size, seq_len]
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)

    # Per-(sample, category) corruption probability in [0, 1). Doubles as the
    # t_val passed to the model for conditioning.
    corruption_amounts = torch.rand(
        batch_size, category_starts.numel(), device=batch.device,
    )  # shape: [batch_size, 4]

    per_position_prob = torch.gather(corruption_amounts, dim=1, index=cat_idx)        # shape: [batch_size, seq_len]
    corruption_mask = (torch.rand_like(per_position_prob) < per_position_prob) & valid  # shape: [batch_size, seq_len]

    # Deterministic replacement: each flipped position becomes its category's
    # <MASK> token.
    replacement = mask_ids[cat_idx]                                                    # shape: [batch_size, seq_len]
    corrupt_batch = torch.where(corruption_mask, replacement, batch)


    return corrupt_batch, corruption_mask, corruption_amounts

def UniformCorruption(batch, attention_masks):
    # Replaces tokens with a uniformly random token from the same attribute category
    # (pitch stays pitch, velocity stays velocity, etc.) rather than the full vocab.
    # This is intentional as cross-category replacement would corrupt the sequence structure.
    # Category is determined by token value via bucketize, not by position, so it stays correct
    # even if a sequence has malformed tokens.
    # Replacements are non-ordinal: the new id is drawn uniformly over the
    # category range with no preference for ids near the original. This is the
    # primary differecne from DiscreteGaussianCorruption.
    batch_size = batch.shape[0]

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
    # Number of corruptable ids per category (= category width inclusive of
    # both endpoints, since both are valid replacement targets).
    category_sizes = category_maxs - category_starts + 1  # shape: [4]

    # Per-position category id + validity mask. Same as Gaussian: bucketize
    # lands PAD / mask / OOV tokens outside any window, so `valid` excludes
    # them from being selected as a source position.
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    min_bounds = category_starts[cat_idx]  # shape: [batch_size, seq_len]
    max_bounds = category_maxs[cat_idx]    # shape: [batch_size, seq_len]
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)

    # % of each sequence to be replaced with new tokens (broken down futher by token
    # catagory).
    corruption_amounts = torch.rand(
        batch_size, category_starts.numel(), device=batch.device,
    )  # shape: [batch_size, 4]

    # For each token-type put the probability of it being corrupted
    # (as generated by currption amounts)
    per_position_prob = torch.gather(corruption_amounts, dim=1, index=cat_idx)        # shape: [batch_size, seq_len]
    # Then randomly choose if we will corrupt each position based on it's
    # catagory's (now same as 'position's') probability of being corrupted.
    to_corrupt = (torch.rand_like(per_position_prob) < per_position_prob) & valid     # shape: [batch_size, seq_len]

    per_position_size = category_sizes[cat_idx].float()                               # shape: [batch_size, seq_len]
    offsets = (torch.rand(batch.shape, device=batch.device) * per_position_size).long() #.long() converts to integers
    # Create a replacement for each position in the sequence
    replacement = category_starts[cat_idx] + offsets                                   # shape: [batch_size, seq_len]
    # Apply the replacement only where we have randomly selected a corruption will occur
    corrupt_batch = torch.where(to_corrupt, replacement, batch)

    # Not stricly neccessary, just added for consistency with DiscreteGaussianCorruption
    applied_abs_delta = (corrupt_batch - batch).abs()
    abs_delta_sums = torch.zeros(
        batch_size, category_starts.numel(), dtype=torch.long, device=batch.device,
    )
    abs_delta_sums.scatter_add_(dim=1, index=cat_idx, src=applied_abs_delta)  # shape: [batch_size, 4]

    return corrupt_batch, abs_delta_sums, corruption_amounts


def HarmonyCorruption(batch,harmonic_content):
    #TODO
    # Given vector of chord/scale ids, corrupt based on harmonic distance. 
    pass

# Copied for API consistency
def IntervalCorruption(batch, attention_masks):
    # Replaces tokens with a reciprocal log_2 / a similar pitch-based version random token from the same attribute category
    # (pitch stays pitch, velocity stays velocity, etc.) rather than the full vocab.
    # This is intentional as cross-category replacement would corrupt the sequence structure.
    # Category is determined by token value via bucketize, not by position, so it stays correct
    # even if a sequence has malformed tokens.
    # Replacements ARE ordinal: the new id is drawn reciprocal log_2 over the
    # category range WITH preference for ids near the original (or the opposite!). This is the
    # primary difference from the other options.
    batch_size = batch.shape[0]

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
    # Number of corruptable ids per category (= category width inclusive of
    # both endpoints, since both are valid replacement targets).
    category_sizes = category_maxs - category_starts + 1  # shape: [4]

    # Per-position category id + validity mask. Same as Gaussian: bucketize
    # lands PAD / mask / OOV tokens outside any window, so `valid` excludes
    # them from being selected as a source position.
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    min_bounds = category_starts[cat_idx]  # shape: [batch_size, seq_len]
    max_bounds = category_maxs[cat_idx]    # shape: [batch_size, seq_len]
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)

    # % of each sequence to be replaced with new tokens (broken down futher by token
    # catagory).
    corruption_amounts = torch.rand(
        batch_size, category_starts.numel(), device=batch.device,
    )  # shape: [batch_size, 4] # For each batch sequence, what proportion of EACH token class is

    # For each token-type put the probability of it being corrupted
    # (as generated by currption amounts)
    per_position_prob = torch.gather(corruption_amounts, dim=1, index=cat_idx)        # shape: [batch_size, seq_len]
    # Then randomly choose if we will corrupt each position based on it's
    # catagory's (now same as 'position's') probability of being corrupted.
    to_corrupt = (torch.rand_like(per_position_prob) < per_position_prob) & valid     # shape: [batch_size, seq_len]

    per_position_size = category_sizes[cat_idx].float()

    # Original token values
    original = batch.float()

    # Relative position inside category
    rel = original - min_bounds.float()

    # Maximum possible offsets left/right
    max_left = rel
    max_right = (max_bounds.float() - original)

    # Build per-position candidate offsets e.g. [-k, ..., -1, 1, ..., +k]

    max_width = int(category_sizes.max().item())

    candidate_offsets = torch.arange(
        -max_width,
        max_width + 1,
        device=batch.device,
    )

    # Remove zero offset
    candidate_offsets = candidate_offsets[candidate_offsets != 0]

    # Shape:
    # [1, 1, num_offsets]
    candidate_offsets = candidate_offsets.view(1, 1, -1)

    # Broadcast validity:
    # Only allow offsets staying inside category bounds
    valid_offsets = (
        (candidate_offsets >= -max_left.unsqueeze(-1)) &
        (candidate_offsets <=  max_right.unsqueeze(-1))
    )

    pitch_probs = melodic_distance_weighting(
        candidate_offsets,
        per_position_size.unsqueeze(-1),
    )  # [B, T, K]

    other_probs = log_weighting(
        candidate_offsets,
        per_position_size.unsqueeze(-1),
    )  # [B, T, K]

    use_pitch = (cat_idx == 0).unsqueeze(-1)

    probs = torch.where(use_pitch, pitch_probs, other_probs)
    probs = probs * valid_offsets.float() # mask
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Sample offsets
   
    B, T, K = probs.shape

    sampled_idx = torch.multinomial(
        probs.view(-1, K),
        num_samples=1,
    ).view(B, T)

    sampled_offsets = candidate_offsets.view(K)[sampled_idx]

    # Apply corruption only where selected
    corrupted = batch.clone()

    new_values = batch + sampled_offsets

    corrupted[to_corrupt] = new_values[to_corrupt]

    return corrupted, corruption_amounts
    


def TempIntervalCorruption(batch,attention_masks,bias="near"):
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
# Smoke tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = dataloader.SymbolicMusicDataset("./data/textro/test")
    loader = DataLoader(dataset, batch_size=5, shuffle=True, num_workers=0,
                        drop_last=False, pin_memory=torch.cuda.is_available())
    batch = next(iter(loader))
    input_ids    = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    batch_size   = input_ids.shape[0]
    token_counts = attention_mask.sum(dim=1)

    category_bounds = [
        ("pitch",      tokenizer.PITCH_IDS_START + 1,      tokenizer.VELOCITY_IDS_START - 1),
        ("velocity",   tokenizer.VELOCITY_IDS_START + 1,   tokenizer.DURATION_IDS_START - 1),
        ("duration",   tokenizer.DURATION_IDS_START + 1,   tokenizer.TIME_SHIFT_IDS_START - 1),
        ("time_shift", tokenizer.TIME_SHIFT_IDS_START + 1, tokenizer.VOCAB_SIZE - 1),
    ]
    mask_id_set = set(tokenizer.MASK_IDs)

    print(f"Loaded batch: shape={tuple(input_ids.shape)}  device={device}")

    # -------------------------------------------------------------------------
    # MaskingCorruption
    # -------------------------------------------------------------------------
    print("\n=== MaskingCorruption ===")
    corrupt_batch, corruption_mask, corruption_amounts = MaskingCorruption(input_ids, attention_mask)

    pad_ok = torch.equal(corrupt_batch[attention_mask == 0], input_ids[attention_mask == 0])
    # Every flipped position must contain one of the 4 mask token ids.
    mask_id_tensor = torch.tensor(tokenizer.MASK_IDs, device=device)
    all_masks_at_corrupted = bool(torch.isin(corrupt_batch[corruption_mask], mask_id_tensor).all().item()) \
                             if corruption_mask.any() else True
    # Unflipped positions must be unchanged.
    unchanged_ok = torch.equal(corrupt_batch[~corruption_mask], input_ids[~corruption_mask])
    print(f"  pad_preserved={pad_ok}  all_corrupted_are_mask={all_masks_at_corrupted}  unchanged_ok={unchanged_ok}")

    # Per-category: every flipped position whose original was in band [lo, hi]
    # must now hold that category's <MASK> id.
    category_mask_ids = [tokenizer.PITCH_IDS_START, tokenizer.VELOCITY_IDS_START,
                         tokenizer.DURATION_IDS_START, tokenizer.TIME_SHIFT_IDS_START]
    for cat_id, (name, lo, hi) in enumerate(category_bounds):
        in_band = (input_ids >= lo) & (input_ids <= hi) & corruption_mask
        if in_band.any():
            expected_id = category_mask_ids[cat_id]
            all_match = bool((corrupt_batch[in_band] == expected_id).all().item())
            print(f"  {name:10s} → <MASK={expected_id}>: {all_match}  (n_flipped={int(in_band.sum())})")

    # Pearson(corruption probability, count of actually-masked positions). For
    # large enough batches this should be strongly positive; with batch_size=5
    # there's some noise but > 0.5 is a reasonable floor.
    category_starts_t = torch.tensor(
        [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
         tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1],
        device=device,
    )
    cat_idx = (torch.bucketize(input_ids, category_starts_t, right=True) - 1).clamp_(min=0)
    mask_counts = torch.zeros(batch_size, 4, dtype=torch.long, device=device)
    mask_counts.scatter_add_(dim=1, index=cat_idx, src=corruption_mask.long())

    probs_flat  = corruption_amounts.flatten().float()
    counts_flat = mask_counts.flatten().float()
    corr = torch.corrcoef(torch.stack([probs_flat, counts_flat]))[0, 1].item()
    print(f"  Pearson(prob, n_masked) = {corr:.3f}  (expect > 0.5)")
    assert corr > 0.5

    # -------------------------------------------------------------------------
    # UniformCorruption
    # -------------------------------------------------------------------------
    print("\n=== UniformCorruption ===")
    corrupt_batch, abs_delta_sums, corruption_amounts = UniformCorruption(input_ids, attention_mask)

    pad_ok = torch.equal(corrupt_batch[attention_mask == 0], input_ids[attention_mask == 0])
    leaked = any(bool((corrupt_batch == m).any().item()) for m in tokenizer.MASK_IDs)
    print(f"  pad_preserved={pad_ok}  mask_id_leaked={leaked}")

    real = attention_mask == 1
    for name, lo, hi in category_bounds:
        in_band = real & (input_ids >= lo) & (input_ids <= hi)
        if in_band.any():
            stayed = bool(((corrupt_batch[in_band] >= lo) & (corrupt_batch[in_band] <= hi)).all().item())
            print(f"  {name:10s} stayed in [{lo},{hi}]: {stayed}  (n={int(in_band.sum())})")

    abs_diff_sum = (input_ids - corrupt_batch).abs().sum().item()
    delta_total  = abs_delta_sums.sum().item()
    print(f"  delta reconcile (must be equal): {abs_diff_sum} == {delta_total} → {abs_diff_sum == delta_total}")
    assert abs_diff_sum == delta_total

    probs_flat  = corruption_amounts.flatten().float()
    deltas_flat = abs_delta_sums.flatten().float()
    corr = torch.corrcoef(torch.stack([probs_flat, deltas_flat]))[0, 1].item()
    print(f"  Pearson(prob, |delta|) = {corr:.3f}  (expect > 0.5)")
    assert corr > 0.5

    # -------------------------------------------------------------------------
    # DiscreteGaussianCorruption
    # -------------------------------------------------------------------------
    print("\n=== DiscreteGaussianCorruption ===")
    corrupt_batch, abs_delta_sums, gaussian_stds = DiscreteGaussianCorruption(input_ids, attention_mask)

    pad_ok = torch.equal(corrupt_batch[attention_mask == 0], input_ids[attention_mask == 0])
    leaked = any(bool((corrupt_batch == m).any().item()) for m in tokenizer.MASK_IDs)
    print(f"  pad_preserved={pad_ok}  mask_id_leaked={leaked}")

    real = attention_mask == 1
    for name, lo, hi in category_bounds:
        in_band = real & (input_ids >= lo) & (input_ids <= hi)
        if in_band.any():
            stayed = bool(((corrupt_batch[in_band] >= lo) & (corrupt_batch[in_band] <= hi)).all().item())
            print(f"  {name:10s} stayed in [{lo},{hi}]: {stayed}  (n={int(in_band.sum())})")

    abs_diff_sum = (input_ids - corrupt_batch).abs().sum().item()
    delta_total  = abs_delta_sums.sum().item()
    print(f"  delta reconcile (must be equal): {abs_diff_sum} == {delta_total} → {abs_diff_sum == delta_total}")
    assert abs_diff_sum == delta_total

    stds_flat   = gaussian_stds.flatten().float()
    deltas_flat = abs_delta_sums.flatten().float()
    corr = torch.corrcoef(torch.stack([stds_flat, deltas_flat]))[0, 1].item()
    print(f"  Pearson(std, |delta|) = {corr:.3f}  (expect > 0.5)")
    assert corr > 0.5
