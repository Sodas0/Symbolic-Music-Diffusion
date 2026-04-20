"""
Music Token Embedding Systems — Structured MIDI Encoding

Two encoder variants:
  - TokenLevelEmbedding: processes the flat token stream (length = 4N)
  - NoteLevelEmbedding:  processes whole notes as compound tokens (length = N)

Both use the paper's factorized positional scheme:
  - Learned per-channel value embeddings (Pitch, Velocity, Duration, TimeShift)
  - Learned channel-type embedding (trainable R^{4 x d_ch}, paper-style)
  - Sinusoidal note-position embedding (paper's p_t)
  - Optional sinusoidal elapsed-time embedding (paper's p_e)

Masking is PER-ATTRIBUTE. Every per-channel embedding table has a dedicated
MASK slot at the top of its vocabulary (see CHANNEL_MASK_IDX below), so a
single masked attribute — e.g. "PITCH_60 VELOCITY_80 <MASK> TIME_SHIFT_3" —
flows through the normal attribute path with a learned per-channel mask
vector. There is NO note-level MASK token; MASK is an attribute value, not
a special token type.

<EOS> is the only remaining note-level special token (used to pad each
segment to a fixed length). It is carried by the ``is_special`` /
``special_ids`` tensors and routed through ``special_embs``.

Also provides:
  - parse_structured_text(path):  str path -> dict of tensors
  - StructuredTextDataset(folder): torch.utils.data.Dataset wrapper
"""

import glob
import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Channel identity (index into the 4-way per-note tuple)
# ---------------------------------------------------------------------------
PITCH     = 0   # t % 4
VELOCITY  = 1
DURATION  = 2
TIMESHIFT = 3

# ---------------------------------------------------------------------------
# Note-level special-token id space. Only <EOS> lives here — MASK is handled
# per-attribute via CHANNEL_MASK_IDX (see below), not through special_embs.
# ---------------------------------------------------------------------------
EOS_ID      = 0
NUM_SPECIAL = 1

# ---------------------------------------------------------------------------
# Per-channel vocabulary sizes. Each table's last index is a dedicated MASK
# slot; this is the ONLY place MASK lives — routing masked attributes
# through the normal attribute path with a learned per-channel mask vector.
#
#   Pitch:     MIDI values 0-127 at indices 0-127, MASK at index 128
#   Velocity:  velocity  0-127 at indices 0-127, MASK at index 128
#   Duration:  bins      0-105 at indices 0-105, MASK at index 106
#   TimeShift: bins      0-105 at indices 0-105, MASK at index 106
# ---------------------------------------------------------------------------
PITCH_VOCAB     = 128 + 1
VELOCITY_VOCAB  = 128 + 1
DURATION_VOCAB  = 106 + 1
TIMESHIFT_VOCAB = 106 + 1

PITCH_MASK_IDX     = PITCH_VOCAB     - 1
VELOCITY_MASK_IDX  = VELOCITY_VOCAB  - 1
DURATION_MASK_IDX  = DURATION_VOCAB  - 1
TIMESHIFT_MASK_IDX = TIMESHIFT_VOCAB - 1
CHANNEL_MASK_IDX = (
    PITCH_MASK_IDX, VELOCITY_MASK_IDX,
    DURATION_MASK_IDX, TIMESHIFT_MASK_IDX,
)


# ---------------------------------------------------------------------------
# Duration / TimeShift bin values in milliseconds.
# MUST stay in sync with _BINS in data_conversions.py.
# ---------------------------------------------------------------------------
_BINS_MS = torch.cat([
    torch.linspace(0.0,  0.98, 50),    # Short  (50 bins, 20 ms step)
    torch.linspace(1.0,  4.9,  40),    # Medium (40 bins, 100 ms step)
    torch.linspace(5.0, 20.0,  16),    # Long   (16 bins, 1 s step)
]) * 1000.0                             # seconds -> milliseconds


# ---------------------------------------------------------------------------
# Positional encoding helpers
# ---------------------------------------------------------------------------
def make_sinusoidal_table(max_len: int, d: int) -> torch.Tensor:
    """Return a (max_len, d) table of sinusoidal embeddings indexed by integer
    positions 0..max_len-1 — standard Vaswani et al. 2017 formula."""
    table = torch.zeros(max_len, d)
    pos   = torch.arange(max_len).unsqueeze(1).float()
    i     = torch.arange(0, d, 2).float()
    freqs = 1.0 / (10000 ** (i / d))
    table[:, 0::2] = torch.sin(pos * freqs)
    table[:, 1::2] = torch.cos(pos * freqs)
    return table


def sinusoidal_embedding_from_values(values: torch.Tensor, d: int) -> torch.Tensor:
    """Sinusoidal embeddings for arbitrary real-valued positions (e.g. elapsed
    milliseconds). Computed in float32 for numerical stability — elapsed-time
    values can be large (up to ~3,000,000 with the paper's 100x scaling).

    values: (...) any shape, real-valued.
    returns: (..., d), float32.
    """
    device = values.device
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    freqs = 1.0 / (10000 ** (i / d))
    angles = values.to(torch.float32).unsqueeze(-1) * freqs   # (..., d/2)
    emb = torch.zeros(*values.shape, d, device=device, dtype=torch.float32)
    emb[..., 0::2] = torch.sin(angles)
    emb[..., 1::2] = torch.cos(angles)
    return emb


# $$$$$$$$\        $$\                                              $$$$$$\    $$\     $$\               $$\ $$\                   $$\
# \__$$  __|       $$ |                                            $$  __$$\   $$ |    $$ |              \__|$$ |                  $$ |
#    $$ | $$$$$$\  $$ |  $$\  $$$$$$\  $$$$$$$\        $$$$\       $$ /  $$ |$$$$$$\ $$$$$$\    $$$$$$\  $$\ $$$$$$$\  $$\   $$\ $$$$$$\    $$$$$$\
#    $$ |$$  __$$\ $$ | $$  |$$  __$$\ $$  __$$\       \____|      $$$$$$$$ |\_$$  _|\_$$  _|  $$  __$$\ $$ |$$  __$$\ $$ |  $$ |\_$$  _|  $$  __$$\
#    $$ |$$ /  $$ |$$$$$$  / $$$$$$$$ |$$ |  $$ |      $$$$\       $$  __$$ |  $$ |    $$ |    $$ |  \__|$$ |$$ |  $$ |$$ |  $$ |  $$ |    $$$$$$$$ |
#    $$ |$$ |  $$ |$$  _$$<  $$   ____|$$ |  $$ |      \____|      $$ |  $$ |  $$ |$$\ $$ |$$\ $$ |      $$ |$$ |  $$ |$$ |  $$ |  $$ |$$\ $$   ____|
#    $$ |\$$$$$$  |$$ | \$$\ \$$$$$$$\ $$ |  $$ |                  $$ |  $$ |  \$$$$  |\$$$$  |$$ |      $$ |$$$$$$$  |\$$$$$$  |  \$$$$  |\$$$$$$$\
#    \__| \______/ \__|  \__| \_______|\__|  \__|                  \__|  \__|   \____/  \____/ \__|      \__|\_______/  \______/    \____/  \_______|

class TokenLevelEmbedding(nn.Module):
    """
    Processes the SME token stream one token at a time.
    Sequence layout (flat): [P0, V0, D0, T0, P1, V1, D1, T1, ...]
    Position t carries:
      - channel type  = t % 4  (which attribute)
      - note index    = t // 4 (which note)

    Masking is PER-ATTRIBUTE: a masked attribute is encoded by writing the
    channel's MASK index (e.g. PITCH_MASK_IDX) into ``token_values`` at that
    position. It flows through the normal attribute path — the per-channel
    embedding table has a dedicated MASK slot, so pitch-mask, velocity-mask,
    duration-mask, and time-shift-mask each get distinct learned vectors.

    ``is_special`` / ``special_ids`` handle only <EOS>. An EOS token is
    routed around the attribute pipeline (via ``special_embs``) and receives
    positional signals (note-index and, optionally, elapsed time) added on
    top so the transformer can still locate it in the sequence.

    Args:
        d_model:          transformer model dimension
        d_val:            dimension of each per-channel value embedding
        max_notes:        maximum number of notes supported (sinusoidal table size)
        d_ch:             dimension of the learned channel-type embedding
                          (paper uses 12)
        use_elapsed_time: if True, also incorporate the paper's p_e
                          (sinusoidal elapsed-time embedding); the caller
                          must pass an elapsed_time tensor to forward().
    """

    def __init__(
        self,
        d_model: int = 384,
        d_val: int = 88,
        max_notes: int = 4096,
        d_ch: int = 12,
        use_elapsed_time: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_val   = d_val
        self.d_ch    = d_ch
        self.use_elapsed_time = use_elapsed_time

        # --- Per-channel value embedding tables ---
        # Each table's top index (CHANNEL_MASK_IDX[ch]) is the per-channel
        # mask slot; masked attributes flow through here like any other value.
        self.channel_embs = nn.ModuleList([
            nn.Embedding(PITCH_VOCAB,     d_val),   # channel 0 = Pitch
            nn.Embedding(VELOCITY_VOCAB,  d_val),   # channel 1 = Velocity
            nn.Embedding(DURATION_VOCAB,  d_val),   # channel 2 = Duration
            nn.Embedding(TIMESHIFT_VOCAB, d_val),   # channel 3 = TimeShift
        ])

        # --- Learned channel-type embedding (paper's p_c, R^{4 x d_ch}) ---
        self.channel_type_emb = nn.Embedding(4, d_ch)

        # --- Note-level special-token embedding (EOS only) ---
        self.special_embs = nn.Embedding(NUM_SPECIAL, d_model)

        # --- Sinusoidal note-position tables (paper's p_t) ---
        # d_val version goes into the concat (attribute path);
        # d_model version is added to EOS tokens post-hoc.
        self.register_buffer(
            'pos_table_val',
            make_sinusoidal_table(max_notes, d_val),
        )
        self.register_buffer(
            'pos_table_model',
            make_sinusoidal_table(max_notes, d_model),
        )

        # --- Projection ---
        # Input: [value(d_val) | channel(d_ch) | note_pos(d_val) | elapsed(d_val if enabled)]
        proj_in = 2 * d_val + d_ch + (d_val if use_elapsed_time else 0)
        self.proj = nn.Linear(proj_in, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        token_values:  torch.Tensor,               # (B, L) attribute token ids (include CHANNEL_MASK_IDX for masked attrs)
        channel_ids:   torch.Tensor,               # (B, L) t % 4
        note_indices:  torch.Tensor,               # (B, L) t // 4
        is_special:    torch.Tensor,               # (B, L) bool, True at <EOS> positions only
        special_ids:   torch.Tensor,               # (B, L) EOS_ID where is_special, ignored elsewhere
        elapsed_time:  Optional[torch.Tensor] = None,  # (B, L) ms since start, required iff use_elapsed_time
    ) -> torch.Tensor:
        """Returns (B, L, d_model)."""
        B, L = token_values.shape
        dtype  = self.proj.weight.dtype
        device = token_values.device
        out = torch.zeros(B, L, self.d_model, device=device, dtype=dtype)

        attr_mask = ~is_special   # (B, L) — True at attribute tokens (incl. masked ones)

        # ---- 1. Attribute tokens (includes per-attribute MASK tokens) ----
        if attr_mask.any():
            # Per-channel value embedding — MASK indices resolve through the
            # same table, producing a learned per-channel mask vector.
            val_emb = torch.zeros(B, L, self.d_val, device=device, dtype=dtype)
            for ch in range(4):
                ch_positions = attr_mask & (channel_ids == ch)
                if ch_positions.any():
                    vals = token_values[ch_positions]                # (n,)
                    val_emb[ch_positions] = self.channel_embs[ch](vals).to(dtype)

            # Learned channel-type embedding (replaces former one-hot)
            ch_emb = self.channel_type_emb(channel_ids).to(dtype)    # (B, L, d_ch)

            # Sinusoidal note-position embedding (p_t)
            pos_idx = note_indices.clamp(0, self.pos_table_val.size(0) - 1)
            pos_emb = self.pos_table_val[pos_idx].to(dtype)          # (B, L, d_val)

            parts = [val_emb, ch_emb, pos_emb]

            # Optional elapsed-time embedding (p_e)
            if self.use_elapsed_time:
                if elapsed_time is None:
                    raise ValueError("elapsed_time is required when use_elapsed_time=True")
                et_pos = 100.0 * elapsed_time   # paper's 100x scale
                et_emb = sinusoidal_embedding_from_values(et_pos, self.d_val).to(dtype)
                parts.append(et_emb)

            x = torch.cat(parts, dim=-1)                              # (B, L, proj_in)
            projected = self.norm(self.proj(x))                       # (B, L, d_model)
            out[attr_mask] = projected[attr_mask]

        # ---- 2. EOS tokens (note-level special) ----
        if is_special.any():
            sp_emb = self.special_embs(special_ids[is_special]).to(dtype)  # (n_sp, d_model)

            # Add sinusoidal note-position signal
            sp_note_pos = note_indices[is_special].clamp(0, self.pos_table_model.size(0) - 1)
            sp_emb = sp_emb + self.pos_table_model[sp_note_pos].to(dtype)

            # Add elapsed-time signal
            if self.use_elapsed_time and elapsed_time is not None:
                et_pos = 100.0 * elapsed_time[is_special]
                sp_emb = sp_emb + sinusoidal_embedding_from_values(et_pos, self.d_model).to(dtype)

            out[is_special] = sp_emb

        return out  # (B, L, d_model)


# $$$$$$$$\        $$\                                             $$\   $$\            $$\
# \__$$  __|       $$ |                                            $$$\  $$ |           $$ |
#    $$ | $$$$$$\  $$ |  $$\  $$$$$$\  $$$$$$$\        $$$$\       $$$$\ $$ | $$$$$$\ $$$$$$\    $$$$$$\
#    $$ |$$  __$$\ $$ | $$  |$$  __$$\ $$  __$$\       \____|      $$ $$\$$ |$$  __$$\\_$$  _|  $$  __$$\
#    $$ |$$ /  $$ |$$$$$$  / $$$$$$$$ |$$ |  $$ |      $$$$\       $$ \$$$$ |$$ /  $$ | $$ |    $$$$$$$$ |
#    $$ |$$ |  $$ |$$  _$$<  $$   ____|$$ |  $$ |      \____|      $$ |\$$$ |$$ |  $$ | $$ |$$\ $$   ____|
#    $$ |\$$$$$$  |$$ | \$$\ \$$$$$$$\ $$ |  $$ |                  $$ | \$$ |\$$$$$$  | \$$$$  |\$$$$$$$\
#    \__| \______/ \__|  \__| \_______|\__|  \__|                  \__|  \__| \______/   \____/  \_______|

class NoteLevelEmbedding(nn.Module):
    """
    Processes notes as single compound tokens by concatenating all four
    per-attribute embeddings into one large vector before projection.
    Sequence layout: [note_0, note_1, ..., note_{N-1}]
    Each note is a tuple (pitch, velocity, duration, timeshift).

    Masking is PER-ATTRIBUTE: writing a channel's MASK index (e.g.
    ``pitches[i] = PITCH_MASK_IDX``) produces the learned per-channel mask
    vector in that slot of the compound concatenation. A "fully masked"
    note is just a note where all four attribute indices are the respective
    CHANNEL_MASK_IDX — there is no separate note-level MASK token.

    ``is_special`` / ``special_ids`` mark only <EOS> notes. Those bypass the
    per-attribute pipeline and get a dedicated learned vector from
    ``special_embs``, with the note-position (and optional elapsed-time)
    signal added on top.

    No channel-type embedding is used here — channel identity is implicit in
    the concatenation order (slot 0 is always pitch, slot 1 always velocity,
    etc.).

    Args:
        d_model:          transformer model dimension
        d_val:            per-attribute embedding dimension
        max_notes:        maximum sequence length in notes
        use_elapsed_time: if True, add the paper's elapsed-time embedding;
                          the caller must pass an elapsed_time tensor to forward().
    """

    def __init__(
        self,
        d_model: int = 384,
        d_val: int = 96,
        max_notes: int = 4096,
        use_elapsed_time: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_val   = d_val
        self.use_elapsed_time = use_elapsed_time

        # Per-channel value embedding tables (top slot is MASK — see
        # CHANNEL_MASK_IDX). Partial masking is implicit: just route masked
        # attributes through their channel's MASK index.
        self.pitch_emb     = nn.Embedding(PITCH_VOCAB,     d_val)
        self.velocity_emb  = nn.Embedding(VELOCITY_VOCAB,  d_val)
        self.duration_emb  = nn.Embedding(DURATION_VOCAB,  d_val)
        self.timeshift_emb = nn.Embedding(TIMESHIFT_VOCAB, d_val)

        # Note-level special-token embedding (EOS only)
        self.special_embs = nn.Embedding(NUM_SPECIAL, d_model)

        # Sinusoidal note-position table (fixed, at d_model since added post-projection)
        self.register_buffer(
            'pos_table',
            make_sinusoidal_table(max_notes, d_model),
        )

        # Projection (4 * d_val -> d_model)
        self.proj = nn.Linear(4 * d_val, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        pitches:     torch.Tensor,    # (B, N) — may contain PITCH_MASK_IDX for masked pitches
        velocities:  torch.Tensor,    # (B, N) — may contain VELOCITY_MASK_IDX for masked velocities
        durations:   torch.Tensor,    # (B, N) — may contain DURATION_MASK_IDX for masked durations
        timeshifts:  torch.Tensor,    # (B, N) — may contain TIMESHIFT_MASK_IDX for masked time-shifts
        is_special:  torch.Tensor,    # (B, N) bool, True at <EOS> notes only
        special_ids: torch.Tensor,    # (B, N) EOS_ID where is_special, ignored elsewhere
        elapsed_time: Optional[torch.Tensor] = None,   # (B, N) ms since start
    ) -> torch.Tensor:
        """Returns (B, N, d_model)."""
        B, N = pitches.shape
        dtype  = self.proj.weight.dtype
        device = pitches.device
        out = torch.zeros(B, N, self.d_model, device=device, dtype=dtype)

        attr_mask = ~is_special   # (B, N) — True at normal notes (incl. partially-masked ones)

        # ---- 1. Attribute notes (includes partial / full per-attribute masks) ----
        if attr_mask.any():
            # Per-channel lookup — masked attrs resolve through their MASK slot,
            # giving a learned per-channel mask vector in the compound concat.
            p_emb = self.pitch_emb(pitches).to(dtype)
            v_emb = self.velocity_emb(velocities).to(dtype)
            d_emb = self.duration_emb(durations).to(dtype)
            t_emb = self.timeshift_emb(timeshifts).to(dtype)

            compound  = torch.cat([p_emb, v_emb, d_emb, t_emb], dim=-1)   # (B, N, 4*d_val)
            projected = self.norm(self.proj(compound))                    # (B, N, d_model)

            # Note-position embedding (p_t)
            pos_idx   = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
            pos_idx   = pos_idx.clamp(0, self.pos_table.size(0) - 1)
            projected = projected + self.pos_table[pos_idx].to(dtype)

            # Optional elapsed-time (p_e)
            if self.use_elapsed_time:
                if elapsed_time is None:
                    raise ValueError("elapsed_time is required when use_elapsed_time=True")
                et_pos = 100.0 * elapsed_time
                et_emb = sinusoidal_embedding_from_values(et_pos, self.d_model).to(dtype)
                projected = projected + et_emb

            out[attr_mask] = projected[attr_mask]

        # ---- 2. EOS notes (note-level special) ----
        if is_special.any():
            sp_emb = self.special_embs(special_ids[is_special]).to(dtype)   # (n_sp, d_model)

            sp_idx   = is_special.nonzero(as_tuple=False)                   # (n_sp, 2)
            note_pos = sp_idx[:, 1].clamp(0, self.pos_table.size(0) - 1)
            sp_emb = sp_emb + self.pos_table[note_pos].to(dtype)

            if self.use_elapsed_time and elapsed_time is not None:
                et_pos = 100.0 * elapsed_time[is_special]
                sp_emb = sp_emb + sinusoidal_embedding_from_values(et_pos, self.d_model).to(dtype)

            out[is_special] = sp_emb

        return out  # (B, N, d_model)


# $$$$$$$$\                    $$\                 $$\          $$\      $$\            $$\               $$\           
# \__$$  __|                   $$ |                \$$\         $$$\    $$$ |           $$ |              \__|          
#    $$ | $$$$$$\  $$\   $$\ $$$$$$\                \$$\        $$$$\  $$$$ | $$$$$$\ $$$$$$\    $$$$$$\  $$\ $$\   $$\ 
#    $$ |$$  __$$\ \$$\ $$  |\_$$  _|        $$$$$$\ \$$\       $$\$$\$$ $$ | \____$$\\_$$  _|  $$  __$$\ $$ |\$$\ $$  |
#    $$ |$$$$$$$$ | \$$$$  /   $$ |          \______|$$  |      $$ \$$$  $$ | $$$$$$$ | $$ |    $$ |  \__|$$ | \$$$$  / 
#    $$ |$$   ____| $$  $$<    $$ |$$\              $$  /       $$ |\$  /$$ |$$  __$$ | $$ |$$\ $$ |      $$ | $$  $$<  
#    $$ |\$$$$$$$\ $$  /\$$\   \$$$$  |            $$  /        $$ | \_/ $$ |\$$$$$$$ | \$$$$  |$$ |      $$ |$$  /\$$\ 
#    \__| \_______|\__/  \__|   \____/             \__/         \__|     \__| \_______|  \____/ \__|      \__|\__/  \__|
                                                                                                                   

def parse_structured_text(path: str) -> dict:
    """Parse a Structured MIDI Encoding text file into token tensors.

    Each line is either
        "PITCH_<p> VELOCITY_<v> DURATION_<d> TIME_SHIFT_<t>"
    (a normal note; any of the four tokens may be "<MASK>") or
        "<EOS> <EOS> <EOS> <EOS>"
    (a padding line marking end-of-segment).

    Masking semantics in the returned tensors:
      - Per-attribute MASK: a "<MASK>" token is recorded as the channel's
        MASK index in the corresponding attribute tensor (e.g.
        ``pitches[n] == PITCH_MASK_IDX``). ``note_is_special[n]`` stays False.
        This flows through the models' normal attribute path and produces a
        learned per-channel mask vector.
      - Full-line EOS: marked with ``note_is_special[n] = True`` and
        ``note_special_ids[n] = EOS_ID``; the note goes through
        ``special_embs`` in both embedding variants.

    Returns a dict with both note-level and token-level (flat) views:
        Note-level  (N,):  pitches, velocities, durations, timeshifts,
                           note_is_special, note_special_ids
        Token-level (4N,): token_values, channel_ids, note_indices,
                           token_is_special, token_special_ids
        Shared:            elapsed_time_per_note (N,),
                           elapsed_time_per_token (4N,)
    """
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]

    N = len(lines)
    pitches    = torch.zeros(N, dtype=torch.long)
    velocities = torch.zeros(N, dtype=torch.long)
    durations  = torch.zeros(N, dtype=torch.long)
    timeshifts = torch.zeros(N, dtype=torch.long)
    note_is_special  = torch.zeros(N, dtype=torch.bool)
    note_special_ids = torch.zeros(N, dtype=torch.long)

    tables = (pitches, velocities, durations, timeshifts)

    for n, line in enumerate(lines):
        toks = line.split()

        # Full-line <EOS> padding: the ONLY note-level special case.
        if all(t == "<EOS>" for t in toks):
            note_is_special[n]  = True
            note_special_ids[n] = EOS_ID
            continue

        # Per-channel parsing. Any "<MASK>" token becomes that channel's
        # MASK index, producing per-attribute masking. Partially-masked
        # lines like "PITCH_60 VELOCITY_80 <MASK> TIME_SHIFT_3" are fine.
        for ch in range(4):
            tok = toks[ch]
            if tok == "<MASK>":
                tables[ch][n] = CHANNEL_MASK_IDX[ch]
            elif tok == "<EOS>":
                # Partial <EOS> is not produced by the standard pipeline;
                # treat as a per-channel mask for robustness.
                tables[ch][n] = CHANNEL_MASK_IDX[ch]
            else:
                tables[ch][n] = int(tok.rsplit("_", 1)[1])

    # Token-level flat view
    L = 4 * N
    token_values = torch.empty(L, dtype=torch.long)
    token_values[0::4] = pitches
    token_values[1::4] = velocities
    token_values[2::4] = durations
    token_values[3::4] = timeshifts

    channel_ids  = torch.arange(L, dtype=torch.long) % 4
    note_indices = torch.arange(L, dtype=torch.long) // 4
    # is_special reflects ONLY the note-level <EOS> state (per-attribute
    # masks flow through the attribute path, not is_special).
    token_is_special  = note_is_special.repeat_interleave(4)
    token_special_ids = note_special_ids.repeat_interleave(4)

    # Elapsed time at each note's start (ms since sequence start). Padded
    # positions have timeshift=0 so the cumulative sum freezes after the last
    # real note, which is fine — those positions are masked out anyway.
    # Masked time-shift tokens don't have a real ms value, so count them as
    # 0 ms; downstream training should also mask the loss at those positions.
    ts_indices = timeshifts.clone()
    ts_indices[ts_indices == TIMESHIFT_MASK_IDX] = 0
    ts_ms = _BINS_MS[ts_indices]                                    # (N,) float
    cum   = torch.cumsum(ts_ms, dim=0)                              # end-of-step
    elapsed_per_note  = torch.cat([torch.zeros(1, dtype=ts_ms.dtype), cum[:-1]])
    elapsed_per_token = elapsed_per_note.repeat_interleave(4)

    return {
        # Note-level
        "pitches":            pitches,
        "velocities":         velocities,
        "durations":          durations,
        "timeshifts":         timeshifts,
        "note_is_special":    note_is_special,
        "note_special_ids":   note_special_ids,
        # Token-level (flat)
        "token_values":       token_values,
        "channel_ids":        channel_ids,
        "note_indices":       note_indices,
        "token_is_special":   token_is_special,
        "token_special_ids":  token_special_ids,
        # Timing
        "elapsed_time_per_note":  elapsed_per_note,
        "elapsed_time_per_token": elapsed_per_token,
    }


class StructuredTextDataset(Dataset):
    """Wraps a folder of Structured MIDI Encoding ``.txt`` files as a
    ``torch.utils.data.Dataset``. Each item is the dict returned by
    ``parse_structured_text``.

    For training you typically wrap this in a DataLoader with a collate
    function that stacks per-note or per-token fields into batches, and
    applies per-attribute masking as a corruption augmentation — e.g.
    randomly replacing ``pitches[i]`` with ``PITCH_MASK_IDX`` for some
    fraction of notes. No ``is_special`` manipulation is needed for
    masking; it's purely an attribute-value change.
    """

    def __init__(self, folder: str, pattern: str = "*.txt"):
        self.paths = sorted(glob.glob(os.path.join(folder, pattern)))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        return parse_structured_text(self.paths[idx])


# ============================================================================
# Quick smoke test
# ============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    B, N = 2, 64   # batch of 2, 64 notes per sequence

    # ------- Version 1: token-level -------
    L = 4 * N

    channel_ids  = (torch.arange(L) % 4).unsqueeze(0).expand(B, -1)
    note_indices = (torch.arange(L) // 4).unsqueeze(0).expand(B, -1)
    token_values = torch.randint(0, 88, (B, L))

    # Per-attribute MASK: write the channel's MASK index directly into
    # token_values. No is_special involvement.
    token_values[:,  8] = PITCH_MASK_IDX        # mask pitch of note 2
    token_values[:, 10] = DURATION_MASK_IDX     # mask duration of note 2
    # EOS at the final note.
    is_special  = torch.zeros(B, L, dtype=torch.bool)
    is_special[:, 252:256]  = True
    special_ids = torch.zeros(B, L, dtype=torch.long)
    special_ids[:, 252:256] = EOS_ID

    # Fake monotonically-increasing elapsed time (in ms)
    elapsed_per_note  = torch.arange(N, dtype=torch.float32) * 100.0  # 100ms steps
    elapsed_per_token = elapsed_per_note.repeat_interleave(4).unsqueeze(0).expand(B, -1)

    v1_plain = TokenLevelEmbedding(d_model=384, d_val=88)
    out = v1_plain(token_values, channel_ids, note_indices, is_special, special_ids)
    print(f"V1 (plain):             output shape = {tuple(out.shape)}")
    assert out[:, 252].abs().sum() > 0, "V1 EOS tokens should be non-zero"
    assert out[:, 0].abs().sum()   > 0, "V1 attribute tokens should be non-zero"

    # Per-channel mask vectors should be distinct between channels — a
    # masked pitch and a masked duration should embed differently because
    # they come from different channel_embs tables.
    probe_values = torch.tensor([
        [PITCH_MASK_IDX, VELOCITY_MASK_IDX, DURATION_MASK_IDX, TIMESHIFT_MASK_IDX]
    ])
    probe_channels    = torch.tensor([[0, 1, 2, 3]])
    probe_notes       = torch.tensor([[0, 0, 0, 0]])
    probe_is_special  = torch.zeros(1, 4, dtype=torch.bool)
    probe_special_ids = torch.zeros(1, 4, dtype=torch.long)
    probe_out = v1_plain(probe_values, probe_channels, probe_notes,
                         probe_is_special, probe_special_ids)
    assert not torch.allclose(probe_out[0, 0], probe_out[0, 2]), \
        "per-channel MASK slots should give distinct embeddings"
    print("V1:  per-channel MASK slots embed distinctly ✓")

    # EOS tokens at different positions should produce different embeddings
    # (the note-position signal is added on top).
    diff_is_special = torch.zeros(B, L, dtype=torch.bool)
    diff_is_special[:, 8:12]    = True   # note 2
    diff_is_special[:, 100:104] = True   # note 25
    diff_special_ids = torch.zeros(B, L, dtype=torch.long)  # all EOS_ID
    out_diff = v1_plain(token_values, channel_ids, note_indices,
                        diff_is_special, diff_special_ids)
    assert not torch.allclose(out_diff[0, 8], out_diff[0, 100]), \
        "EOS tokens at different positions should differ"
    print("V1:  EOS tokens carry positional signal ✓")

    v1_et = TokenLevelEmbedding(d_model=384, d_val=88, use_elapsed_time=True)
    out_et = v1_et(token_values, channel_ids, note_indices, is_special, special_ids,
                   elapsed_time=elapsed_per_token)
    print(f"V1 (with elapsed-time): output shape = {tuple(out_et.shape)}")

    # ------- Version 2: note-level -------
    pitches    = torch.randint(0, 128, (B, N))   # real MIDI range
    velocities = torch.randint(0, 128, (B, N))
    durations  = torch.randint(0, 106, (B, N))
    timeshifts = torch.randint(0, 106, (B, N))

    # Partial MASK: mask just the duration of note 2.
    durations[:, 2] = DURATION_MASK_IDX
    # EOS at the final note.
    is_special_n = torch.zeros(B, N, dtype=torch.bool)
    is_special_n[:, N-1] = True
    special_ids_n = torch.zeros(B, N, dtype=torch.long)
    special_ids_n[:, N-1] = EOS_ID

    elapsed_n = torch.arange(N, dtype=torch.float32).unsqueeze(0).expand(B, -1) * 100.0

    v2_plain = NoteLevelEmbedding(d_model=384, d_val=96)
    out_v2 = v2_plain(pitches, velocities, durations, timeshifts,
                      is_special_n, special_ids_n)
    print(f"V2 (plain):             output shape = {tuple(out_v2.shape)}")

    v2_et = NoteLevelEmbedding(d_model=384, d_val=96, use_elapsed_time=True)
    out_v2_et = v2_et(pitches, velocities, durations, timeshifts,
                      is_special_n, special_ids_n, elapsed_time=elapsed_n)
    print(f"V2 (with elapsed-time): output shape = {tuple(out_v2_et.shape)}")

    # ------- Parser: partial-mask handling -------
    import tempfile
    content = (
        "PITCH_60 VELOCITY_80 DURATION_5 TIME_SHIFT_3\n"
        "PITCH_62 VELOCITY_80 <MASK> TIME_SHIFT_3\n"
        "<MASK> VELOCITY_80 DURATION_5 <MASK>\n"
        "<EOS> <EOS> <EOS> <EOS>\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(content)
        partial_path = f.name
    try:
        p = parse_structured_text(partial_path)
        # Line 1 (unmasked): normal indices, not special
        assert p["durations"][0].item() == 5
        assert not p["note_is_special"][0]
        # Line 2 (duration masked): duration has MASK slot, others normal,
        # note is NOT flagged special.
        assert p["pitches"][1].item()    == 62
        assert p["durations"][1].item()  == DURATION_MASK_IDX
        assert p["timeshifts"][1].item() == 3
        assert not p["note_is_special"][1]
        # Line 3 (pitch & timeshift masked): two per-channel MASK slots,
        # note is NOT flagged special.
        assert p["pitches"][2].item()    == PITCH_MASK_IDX
        assert p["velocities"][2].item() == 80
        assert p["timeshifts"][2].item() == TIMESHIFT_MASK_IDX
        assert not p["note_is_special"][2]
        # Line 4 (full EOS): note_is_special=True, special_ids=EOS_ID
        assert p["note_is_special"][3]
        assert p["note_special_ids"][3].item() == EOS_ID
        print("Parser: per-attribute masks stored in per-channel MASK slots ✓")

        # Confirm the masked fields actually feed through the models cleanly
        v2 = NoteLevelEmbedding(d_model=384, d_val=96)
        out_masked = v2(
            p["pitches"].unsqueeze(0),
            p["velocities"].unsqueeze(0),
            p["durations"].unsqueeze(0),
            p["timeshifts"].unsqueeze(0),
            p["note_is_special"].unsqueeze(0),
            p["note_special_ids"].unsqueeze(0),
        )
        assert out_masked.shape == (1, 4, 384)
        print("V2 processes partially-masked notes without error ✓")
    finally:
        os.unlink(partial_path)

    # ------- Parser + Dataset round-trip against a real file -------
    import glob as _glob
    sample_glob = _glob.glob(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "textro", "train", "*.txt"
    ))
    if sample_glob:
        sample_path = sample_glob[0]
        parsed = parse_structured_text(sample_path)
        print(f"\nParsed {os.path.basename(sample_path)}:")
        for k, v in parsed.items():
            print(f"  {k:<25} shape={tuple(v.shape)}  dtype={v.dtype}")

        v1 = TokenLevelEmbedding(d_model=384, d_val=88, use_elapsed_time=True)
        out_real = v1(
            parsed["token_values"].unsqueeze(0),
            parsed["channel_ids"].unsqueeze(0),
            parsed["note_indices"].unsqueeze(0),
            parsed["token_is_special"].unsqueeze(0),
            parsed["token_special_ids"].unsqueeze(0),
            elapsed_time=parsed["elapsed_time_per_token"].unsqueeze(0),
        )
        print(f"V1 on real file:  {tuple(out_real.shape)}")

        v2 = NoteLevelEmbedding(d_model=384, d_val=96, use_elapsed_time=True)
        out_real2 = v2(
            parsed["pitches"].unsqueeze(0),
            parsed["velocities"].unsqueeze(0),
            parsed["durations"].unsqueeze(0),
            parsed["timeshifts"].unsqueeze(0),
            parsed["note_is_special"].unsqueeze(0),
            parsed["note_special_ids"].unsqueeze(0),
            elapsed_time=parsed["elapsed_time_per_note"].unsqueeze(0),
        )
        print(f"V2 on real file:  {tuple(out_real2.shape)}")

        ds = StructuredTextDataset(os.path.dirname(sample_path))
        print(f"StructuredTextDataset: {len(ds)} files")
    else:
        print("\n(skipped real-file test — no sample found under textro/train/)")

    print("\nAll assertions passed.")
