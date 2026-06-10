

import torch
import fractions
import numpy as np


# ------------------------------------------------------------
# Precompute distance matrices constants ONCE
# ------------------------------------------------------------

_melodic_distance_base = []

for i in range(128):
    row = []
    for k in range(-i,128-i):
        f = fractions.Fraction(2 ** (abs(k) / 12)).limit_denominator(12)

        val = abs(np.log2(f.numerator * f.denominator))

        # Avoid division by zero for k=0
        if val == 0:
            val = 1e-8
        row.append(val)
    _melodic_distance_base.append(row)

_melodic_distance_base = torch.tensor(
    _melodic_distance_base,
    dtype=torch.float32,
)

_melodic_weights = 1.0/ _melodic_distance_base

_melodic_weights = _melodic_weights.fill_diagonal_(0)
_melodic_weights = _melodic_weights/_melodic_weights.sum(
        dim=-1,
        keepdim=True,
    )
_melodic_distance_powers = torch.stack([torch.linalg.matrix_power(_melodic_weights,i) for i in range(1,13)])
_melodic_weights = None
_log_base = []
for i in range(128):
    row = []
    for k in range(-i,128-i):
        val = abs(np.log2(abs(k) + 2))

        # Avoid division by zero for k=0
        if val == 0:
            val = 1e-8
        row.append(val)
    _log_base.append(row)


_log_base = torch.tensor(
    _log_base,
    dtype=torch.float32,
)

_log_base = 1.0/ _log_base

_log_base = _log_base.fill_diagonal_(0)
_log_base = _log_base/_log_base.sum(
        dim=-1,
        keepdim=True,
    )
_log_powers = torch.stack([torch.linalg.matrix_power(_log_base,i) for i in range(1,13)])
_log_base = None


_melodic_distance_powers_cache = {}
_log_powers_cache = {}


def get_melodic_powers(device):
    if device not in _melodic_distance_powers_cache:
        _melodic_distance_powers_cache[device] = _melodic_distance_powers.to(device)
    return _melodic_distance_powers_cache[device]


def get_log_powers(device):
    if device not in _log_powers_cache:
        _log_powers_cache[device] = _log_powers.to(device)
    return _log_powers_cache[device]



# ------------------------------------------------------------
# Precompute distance matrices constants ONCE
# ------------------------------------------------------------


R = np.zeros((128,128))
for i in range(128):
    for j in range(128):
        if i != j:

            R[i,j] = _melodic_distance_base[i][j]
        else:
            continue

np.fill_diagonal(R,-R.sum(axis=1))

_melodic_rate_matrix = torch.tensor(
    R,
    dtype=torch.float32,
)


_log_rate = np.zeros((128,128))
for i in range(128):
    row = []
    for k in range(-i,128-i):
        val = abs(np.log2(abs(k) + 2))

        # Avoid division by zero for k=0
        if val == 0:
            val = 1e-8
        _log_rate[i][k] = val


np.fill_diagonal(_log_rate,-_log_rate.sum(axis=1))
_log_rate = torch.tensor(
    _log_rate,
    dtype=torch.float32,
)



def new_melodic_distance_weighting(pitch_ids,t):
    """
    offsets: tensor [..., K]
    t: [B x 1] in [0,1)
    Returns:
        normalized weights with same shape
    """

    
    K = _melodic_rate_matrix.shape[-1] # prob_distribution width
    
    B,T = pitch_ids.shape
    Rt = 0.256/50 *t.reshape(-1,1,1)* _melodic_rate_matrix.expand(B,-1,-1).to(pitch_ids.device)
    batch_res = torch.linalg.matrix_exp(Rt)
    only_rel = torch.gather(batch_res,1,pitch_ids.unsqueeze(-1).expand(-1,-1,K))
    return only_rel



def new_log_weighting(ids,t):  
    
    K = _log_rate.shape[-1] # prob_distribution width
    

    B,T = ids.shape
    Rt = 0.256/50 *t.reshape(B,-1,1,1)* _log_rate.unsqueeze(0).expand(B,3,-1,-1).to(ids.device)
    batch_res = torch.linalg.matrix_exp(Rt)
    res = torch.gather(batch_res,2,ids.unsqueeze(-1).unsqueeze(1).expand((-1,3,-1,K))) # [B x 3 x K x K], [B x 3 x L x K] -> [B x 3 x L x K]
    res = res.permute(0,2,1,3) # [B x L x 3 x K]
    return res

# ------------------------------------------------------------
# Vectorized melodic distance
# -----------------------------------------------------------


def melodic_distance_weighting(pitch_ids,t): 
    """
    pitch_ids: tensor [..., K]
    t: [B x 1] in [0,1)
    Returns:
        normalized probabilities B x L X K
    """
    
    device = pitch_ids.device
    powers = get_melodic_powers(device)
    t_quantized = torch.clamp(torch.floor(t * 12),max=11).to(torch.int64)# now between 0-11
    K = powers[t_quantized].shape[-1] # prob_distribution width
    res = torch.gather(powers[t_quantized],1,pitch_ids.unsqueeze(-1).expand((-1,-1,K))) # [B x K x K], [B x L x K] -> [B x L x K]

    return res

def log_weighting(ids,t):
    """
    ids: tensor [..., K]
    t: [B x 3] in [0,1)
    Returns:
        normalized probabilities B x L x 3 x K
    """
    device = ids.device
    powers = get_log_powers(device)

    t_quantized = torch.clamp(torch.floor(t * 12),max=11).to(torch.int64)# now between 0-11
    K = powers[t_quantized].shape[-1] # prob_distribution width
    res = torch.gather(powers[t_quantized],2,ids.unsqueeze(1).unsqueeze(-1).expand((-1,3,-1,K))) # [B x 3 x K x K], [B x 3 x L x K] -> [B x 3 x L x K]
    res = res.permute(0,2,1,3) # [B x L x 3 x K]
    return res


def _get_chord(notes):
    # TODO implement later
    pass

def _get_scale(notes):
    # TODO implement later
    pass

def analyze_harmony(X,window=5,t=None,mode="chord"):
    # Determine the harmonic content of pitches in a certain token window size. 
    # Option 1: For window size K, read all pitches in, match to closest scale/chord
    # Option 2a: For time duration T, read all pitches that start (or end [2b]) in that window
    # Option 3: for a token window size K, determine minimum tokens < K such that all sounding tokens end
    # TODO implement later after class


    pass


#TODO: continue development
def exponential_weighting(id,MAX,temp=1):
    full = torch.concat((-1*torch.arange(-id,0),torch.arange(1,MAX-id+1)))
    vweights = 1/torch.exp(full/temp)
    vweights = vweights/vweights.sum(dim=-1)
    return vweights


