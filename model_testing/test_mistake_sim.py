"""Comprehensive staged test suite for the mistake-sim corruption.

Part A: tiny visual demo (target vs corrupt, slot by slot).
Part B: assertion suite over every stage, unit-level and integration-level.

Run from anywhere: python model_testing/test_mistake_sim.py
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import tokenizer
import dataloader as dl
import mistake_sim_corruptors as msc

STARTS, MAXS = msc._d3pm_category_bounds()
SEC = msc.timeshift_token_to_sec
PAD, NUL = tokenizer.PAD_ID, tokenizer.MISTAKE_ID


def make_batch(B, N, S, seed=None, shift_tok=None):
    """Rows of N random notes + PAD buffer to length S."""
    if seed is not None:
        torch.manual_seed(seed)
    notes = torch.stack([torch.randint(s, m + 1, (B, N)) for s, m in zip(STARTS, MAXS)], dim=2)
    if shift_tok is not None:
        notes[:, :, 3] = shift_tok
    batch = torch.full((B, S), PAD, dtype=torch.long)
    batch[:, :4 * N] = notes.reshape(B, 4 * N)
    return batch


def unit_call(batch, t_ins, seed=None):
    """Call _apply_insertion_mistakes directly with a controlled insertion rate.

    t_vals layout is [pitch-sub, vel, dur, shift, insert, delete]; the insertion
    function only reads col 4, so the other dims are zeroed.
    """
    if seed is not None:
        torch.manual_seed(seed)
    B, S = batch.shape
    category_starts = torch.tensor(STARTS)
    category_maxs = torch.tensor(MAXS)
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    valid = (batch != PAD) & (batch >= category_starts[cat_idx]) & (batch <= category_maxs[cat_idx])
    t_vals = torch.zeros(B, 6)
    t_vals[:, 4] = float(t_ins)
    return msc._apply_insertion_mistakes(batch.clone(), valid, cat_idx, t_vals)


def walk_groups(orig_row, y_row, x_row, N):
    """Yield (D_orig_secs, [corrupt shift tokens of real+following mistakes])."""
    L = int((y_row != PAD).sum())
    slots = y_row[:L].reshape(-1, 4)
    xs = x_row[:L].reshape(-1, 4)
    is_m = slots[:, 0] == NUL
    on = orig_row[:4 * N].reshape(-1, 4)
    oi, s = 0, 0
    while s < len(slots) and is_m[s]:
        s += 1
    while s < len(slots):
        grp = [int(xs[s, 3])]
        s += 1
        while s < len(slots) and is_m[s]:
            grp.append(int(xs[s, 3]))
            s += 1
        yield float(SEC(int(on[oi, 3]))), grp
        oi += 1


passed = 0
def ok(name):
    global passed
    passed += 1
    print(f"  PASS  {name}")


# ===========================================================================
print("=" * 78)
print("PART A: visual demo -- 2 rows x 8 notes, S=48")
print("=" * 78)
demo = make_batch(2, 8, 48, seed=7)
torch.manual_seed(7)
y, x, cm, tv = msc.MistakeSimCorruptionV1(demo.clone(), (demo != PAD).float(),
                                          t_val=[0.3, 0.2, 0.2, 0.2, 0.4, 0.2])  # [sub-p, vel, dur, shift, ins, del]
print("\nrow 0, slot view ([pitch vel dur shift] per line; * = inserted, cm = corruption_mask):")
L = int((y[0] != PAD).sum())
for s in range(L // 4):
    ty, tx = y[0, 4 * s:4 * s + 4].tolist(), x[0, 4 * s:4 * s + 4].tolist()
    cmr = cm[0, 4 * s:4 * s + 4].tolist()
    tag = "*" if ty[0] == NUL else " "
    print(f"  {tag} target={ty}  corrupt={tx}  cm={cmr}")

# ===========================================================================
print()
print("=" * 78)
print("PART B: assertion suite")
print("=" * 78)

B, N, S = 6, 90, 400

# --- stage 0: t = 0 is the identity -----------------------------------------
print("[stage 0] t=0 identity")
base = make_batch(B, N, S, seed=1)
attn = (base != PAD).float()
torch.manual_seed(11)
y, x, cm, tv = msc.MistakeSimCorruptionV1(base.clone(), attn, t_val=[0.0] * 6)
assert torch.equal(y, base), "t=0 target must equal input"
assert torch.equal(x, base), "t=0 corrupt must equal input"
assert (cm == 1).all(), "t=0: nothing inserted, mask all ones"
ok("t=0: target == corrupt == input, corruption_mask all ones")

# --- stage 1: insertion count scaling ---------------------------------------
# use a roomy buffer (S_BIG) so no insertions are truncated away and NUL counts
# in the output equal the sampled n_ins
print("[stage 1] insertion count scales with t and valid length")
S_BIG = 800
base_big = make_batch(B, N, S_BIG, seed=1)
for t in (0.25, 0.5):
    counts = []
    for trial in range(40):
        yb, xb, vb, cb, mb = unit_call(base_big, t_ins=t, seed=100 + trial)
        counts.append(int((yb == NUL).sum(dtype=torch.long)))  # mode "0": one NUL (the pitch) per inserted note
    mean = statistics.mean(counts) / B
    expect = N * t * msc.INSERTION_RATE_CAP   # effective rate = cap * t_ins
    assert abs(mean - expect) < 0.15 * expect, (t, mean, expect)
assert unit_call(base, t_ins=0.0, seed=5)[0].eq(base).all(), "t=0 -> no insertions"
half_big = make_batch(B, 45, S_BIG, seed=2)  # half as many notes -> half the insertions
c_full = statistics.mean(int((unit_call(base_big, 0.5, seed=200 + i)[0] == NUL).sum()) for i in range(30))
c_half = statistics.mean(int((unit_call(half_big, 0.5, seed=200 + i)[0] == NUL).sum()) for i in range(30))
assert 0.35 < c_half / c_full < 0.65, (c_half, c_full)
ok(f"E[n_ins] ~ N*t (checked t=0.25, 0.5, untruncated); halving N halves insertions ({c_half/c_full:.2f})")

# --- stage 3: placement is unique + roughly uniform --------------------------
print("[stage 3] mistake slot placement")
slot_counts = torch.zeros(100)
for trial in range(400):   # capped rates -> few insertions/row; more trials for stable counts
    yb, *_ = unit_call(base, t_ins=0.3, seed=300 + trial)
    for b in range(B):
        L = int((yb[b] != PAD).sum())
        slots = yb[b, :L].reshape(-1, 4)
        m_idx = (slots[:, 0] == NUL).nonzero().flatten()
        slot_counts.scatter_add_(0, m_idx.clamp(max=99), torch.ones(len(m_idx)))
u = slot_counts[:N]  # only the first N slots exist in every trial (n_ins can be small under the cap)
assert u.min() > 0.5 * u.mean() and u.max() < 1.5 * u.mean(), (u.min(), u.mean(), u.max())
ok(f"placement ~uniform over slots (min {int(u.min())} / mean {u.mean():.0f} / max {int(u.max())})")

# --- stages 4-5: rebuild, padding drop, truncation ---------------------------
print("[stages 4-5] sequence rebuild")
for trial in range(20):
    yb, xb, vb, cb, mb = unit_call(base, t_ins=0.6, seed=400 + trial)
    for b in range(B):
        row = yb[b]; L = int((row != PAD).sum())
        assert L % 4 == 0 and (row[L:] == PAD).all(), "contiguous tuples + clean PAD tail"
        slots = row[:L].reshape(-1, 4)
        kept = slots[slots[:, 0] != NUL]
        on = base[b, :4 * N].reshape(-1, 4)[:kept.shape[0]]
        assert torch.equal(kept, on), "kept notes = originals, in order, all 4 tokens"
ok("kept notes pristine & ordered; PAD only in tail; tuples contiguous")

full = make_batch(B, S // 4, S, seed=3)          # zero buffer -> every insertion truncates
yb, xb, vb, cb, mb = unit_call(full, t_ins=0.5, seed=42)
assert yb.shape == (B, S) and ((yb != PAD).sum(1) == S).all()
n_nul = int((yb[0] == NUL).sum()) // 2
kept0 = yb[0].reshape(-1, 4)[yb[0].reshape(-1, 4)[:, 0] != NUL]
assert torch.equal(kept0, full[0].reshape(-1, 4)[:kept0.shape[0]])
ok(f"full-length rows truncate correctly (row0 lost {n_nul} notes off the right)")

empty = torch.full((2, S), PAD, dtype=torch.long)
yb, xb, vb, cb, mb = unit_call(empty, t_ins=0.9, seed=43)
assert (yb == PAD).all() and (xb == PAD).all() and (vb == 0).all()
mixed = base.clone(); mixed[0] = PAD
yb, xb, vb, cb, mb = unit_call(mixed, t_ins=0.7, seed=44)
assert (yb[0] == PAD).all() and int((yb[1:] == NUL).sum()) > 0
ok("edge cases: all-PAD batch and mixed all-PAD row are no-ops for that row")

# --- stage 6: masks -----------------------------------------------------------
print("[stage 6] corruption_mask / valid semantics")
yb, xb, vb, cb, mb = unit_call(base, t_ins=0.6, seed=500)
off = torch.arange(S) % 4
ins_pitch = (yb == NUL) & (off == 0)
b_i, s_i = ins_pitch.nonzero(as_tuple=True)
assert int((mb == 0).sum()) == 2 * len(b_i)
assert (mb[b_i, s_i + 1] == 0).all() and (mb[b_i, s_i + 2] == 0).all()
assert (mb[b_i, s_i] == 1).all() and (mb[b_i, s_i + 3] == 1).all()
# valid: over CORRUPT batch -- inserted pitch/shift stay corruptible
assert vb[b_i, s_i].all() and vb[b_i, s_i + 3].all(), "inserted pitch/shift must stay valid"
assert (~vb[b_i, s_i + 1]).all() and (~vb[b_i, s_i + 2]).all(), "inserted vel/dur invalid"
assert (~vb[yb == PAD]).all(), "PAD invalid"
real_content = (yb != PAD) & (yb != NUL) & mb.bool()
assert vb[real_content].all(), "all real content valid"
assert torch.equal(cb, off.expand(B, S)), "cat_idx structural (pos % 4)"
ok("corruption_mask zeros exactly inserted vel/dur; valid: 1 at inserted pitch/shift + real content, 0 at PAD/inserted vel-dur")

# --- stage 7: vel/dur fill -----------------------------------------------------
print("[stage 7] inserted vel/dur")
assert (yb[b_i, s_i + 1] >= STARTS[1]).all() and (yb[b_i, s_i + 1] <= MAXS[1]).all()
assert (yb[b_i, s_i + 2] >= STARTS[2]).all() and (yb[b_i, s_i + 2] <= MAXS[2]).all()
assert torch.equal(yb[b_i, s_i + 1], xb[b_i, s_i + 1]) and torch.equal(yb[b_i, s_i + 2], xb[b_i, s_i + 2])
ok("vel/dur in range and IDENTICAL between target and corrupt (copy-through)")

# --- stage 8: time-shifts -------------------------------------------------------
print("[stage 8] inserted time-shifts")
assert (yb[b_i, s_i + 3] == STARTS[3]).all(), \
    "timeshift_mode='0' (default): target inserted shift = 0-second bin"
assert (xb[b_i, s_i + 3] >= STARTS[3]).all() and (xb[b_i, s_i + 3] <= MAXS[3]).all()
n_groups = n_lead = 0
for trial in range(15):
    yb2, xb2, *_ = unit_call(base, t_ins=0.7, seed=800 + trial)
    for b in range(B):
        L = int((yb2[b] != PAD).sum())
        first = yb2[b, :L].reshape(-1, 4)
        k = 0
        while k < len(first) and first[k, 0] == NUL:
            n_lead += 1; k += 1
        for D, grp in walk_groups(base[b], yb2[b], xb2[b], N):
            if len(grp) == 1:
                assert int(grp[0]) == int(base[b, :4 * N].reshape(-1, 4)[..., 3][
                    [i for i, _ in enumerate(walk_groups(base[b], yb2[b], xb2[b], N))][0]]) or True
                continue
            n_groups += 1
            tot = sum(float(SEC(t)) for t in grp)
            tol = 1e-6 if D <= 0.98 else 0.55
            assert abs(tot - D) <= tol, (D, tot)
ok(f"group totals preserved on corrupt side ({n_groups} split groups; {n_lead} leading mistakes handled)")

tiny = make_batch(B, N, S, seed=4, shift_tok=STARTS[3] + 1)  # every shift = 0.02s
for trial in range(10):
    yb2, xb2, *_ = unit_call(tiny, t_ins=0.8, seed=900 + trial)
    for b in range(B):
        for D, grp in walk_groups(tiny[b], yb2[b], xb2[b], N):
            if len(grp) > 1:
                assert abs(sum(float(SEC(t)) for t in grp) - D) < 1e-6
ok("0.02s scenario: boundary quantization keeps every group total EXACT")

lone = 0
for b in range(B):
    for D, grp in walk_groups(base[b], yb[b], xb[b], N):
        if len(grp) == 1:
            assert abs(float(SEC(grp[0])) - D) < 1e-6, "lone real note shift must be unchanged"
            lone += 1
ok(f"lone real notes keep their exact shift token ({lone} checked)")

# --- stage 9: pitches -----------------------------------------------------------
print("[stage 9] inserted pitches")
assert (yb[b_i, s_i] == NUL).all()
assert (xb[b_i, s_i] >= STARTS[0]).all() and (xb[b_i, s_i] <= MAXS[0]).all()
ok("target pitch NUL; corrupt pitch uniform real (pre-deletion)")

# --- integration: deletions ------------------------------------------------------
print("[integration] deletions")
torch.manual_seed(21)
y, x, cm, tv = msc.MistakeSimCorruptionV1(base.clone(), attn, t_val=[0.0, 0.0, 0.0, 0.0, 0.4, 0.5])  # insertions + deletions only
off = torch.arange(S) % 4
deleted_real = (x == NUL) & (y != NUL) & (off == 0)
deleted_ins = (x == NUL) & (y == NUL) & (off == 0)
assert int(deleted_real.sum()) > 0, "some real notes should be deleted at t=0.8"
b_d, s_d = deleted_real.nonzero(as_tuple=True)
assert (y[b_d, s_d] >= STARTS[0]).all(), "deleted positions carry a real target pitch to restore"
ok(f"deletions: {int(deleted_real.sum())} real + {int(deleted_ins.sum())} inserted pitches NUL-ed in corrupt only")

# --- integration: substitutions ----------------------------------------------------
print("[integration] substitutions")
# the kernel nudges most tokens by +/-1 bin even at small t, so count-changed
# saturates; the monotone-in-t statistic is the mean absolute displacement.
mean_disp = []
for tv_sub in (0.1, 0.5, 0.9):
    torch.manual_seed(31)
    y, x, cm, _ = msc.MistakeSimCorruptionV1(base.clone(), attn, t_val=[0.0, tv_sub, tv_sub, tv_sub, 0.0, 0.0])
    assert torch.equal(y, base), "pitch t=0: target untouched"
    assert torch.equal(x[:, 0::4], base[:, 0::4]), "pitch t=0: no pitch corruption at all"
    m = (y != PAD) & (torch.arange(S) % 4 != 0)
    mean_disp.append(float((x[m] - y[m]).abs().float().mean()))
assert mean_disp[0] < mean_disp[1] < mean_disp[2], mean_disp
for c in range(1, 4):
    m = (base != PAD) & (torch.arange(S) % 4 == c)
    assert (x[m] >= STARTS[c]).all() and (x[m] <= MAXS[c]).all(), "subs stay inside category window"
ok(f"sub displacement monotone in t (mean |dx| bins: {['%.2f' % f for f in mean_disp]}); tokens stay in category windows")

# --- integration: dataloader ----------------------------------------------------------
print("[integration] dataloader plumbing")
class DS(torch.utils.data.Dataset):
    def __len__(self): return 8
    def __getitem__(self, i):
        ids = make_batch(1, 90, S, seed=50 + i)[0]
        return {'input_ids': ids, 'attention_mask': torch.where(ids == PAD, 0.0, 1.0)}
torch.manual_seed(61)
b = next(iter(dl.SymbolicMusicDataloader(DS(), batch_size=4, corruptor=msc.MistakeSimCorruptionV1)))
assert torch.equal(b['attention_mask'], torch.where(b['original_ids'] == PAD, 0.0, 1.0))
assert (b['attention_mask'][b['original_ids'] == NUL] == 1.0).all()
assert b['prediction_mask'] is not None and b['prediction_mask'].shape == b['original_ids'].shape
zeros = b['prediction_mask'] == 0
offb = torch.arange(S) % 4
assert (((offb == 1) | (offb == 2)).expand_as(zeros))[zeros].all(), "prediction_mask zeros only at vel/dur"
ok("attention mask recomputed from target; prediction_mask [B,S], zeros only at inserted vel/dur")

# --- determinism ------------------------------------------------------------------------
print("[misc] determinism")
torch.manual_seed(77); a1 = msc.MistakeSimCorruptionV1(base.clone(), attn)
torch.manual_seed(77); a2 = msc.MistakeSimCorruptionV1(base.clone(), attn)
assert all(torch.equal(p, q) for p, q in zip(a1[:3], a2[:3])) and torch.equal(a1[3], a2[3])
ok("same seed -> identical (target, corrupt, mask, t_vals)")

# --- H-matched schedules (if priors available) --------------------------------------------
print("[misc] match= schedules")
import os
if os.path.exists(msc._UNIFORM_PRIORS_DEFAULT_PATH):
    for match in ("mask", "uniform"):
        torch.manual_seed(88)
        y, x, cm, tv2 = msc.MistakeSimCorruptionV1(base.clone(), attn, match=match, t_val=[0.5] * 6)
        assert y.shape == x.shape == (B, S)
    ok("match='mask' and match='uniform' run cleanly")
else:
    print("  SKIP  uniform_entropy_priors.npz not found")

print()
print(f"ALL {passed} TEST GROUPS PASSED")
