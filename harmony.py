import matplotlib.pyplot as plt
import numpy as np
import torch
import fractions

SEMITONE_DISTANCE_TABLE  = []

for k in range(12):
    f = fractions.Fraction(2 ** (k / 12)).limit_denominator(12)

    val = abs(np.log2(f.numerator * f.denominator))

    # Avoid division by zero for k=0
    if val == 0:
        val = 1e-6

    SEMITONE_DISTANCE_TABLE .append(val)

SEMITONE_DISTANCE_TABLE  = torch.tensor(
    SEMITONE_DISTANCE_TABLE ,
    dtype=torch.float32,
)

def melodic_distance_weighting(offsets):
    """
    offsets: tensor [..., K]

    Returns:
        normalized weights with same shape
    """

    device = offsets.device

    abs_offsets = offsets.abs()

    # Octave multiplier
    octave_ids = 1 + (abs_offsets // 12)

    # Pitch class lookup
    semitone_ids = abs_offsets % 12

    base_distances = SEMITONE_DISTANCE_TABLE.to(device)[semitone_ids]

    distances = octave_ids.float() * base_distances

    unnorm_weights = 1.0 / distances.clamp_min(1e-8)

    weights = unnorm_weights / unnorm_weights.sum(
        dim=-1,
        keepdim=True,
    )

    return weights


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



#def _melodic_distance(a,b,fundamental=None,min_value=0,max_value=127):
def melodic_distance(offsets):
    # for two pitches, return the approximate melodic distance
    # I use the 12-TET formula from Cubarsi, R. (2019).
    # Harmonic distance in intervals and chords. Journal of Mathematics and Music, 13(1), 85–106. https://doi.org/10.1080/17459737.2019.1608600
    # When fundamental is None, we assume "a" is the fundamental and measure distance wrt to b with the above formula. 
    # When fundamental is a different pitch, we have to use the graph...and I don't want to do that so it will be left for future work
    # the min and max values are there fore MIDI-notation adaptibility. Some notations use different pitch values.
    
    
    octave_ids = 1 + np.array([[id//12 for id in abs(offsets[i])] for i in range(len(offsets))])
    fracs = [[fractions.Fraction(2**(k/12)).limit_denominator(12) for k in abs(offsets[i])] for i in range(len(offsets))]
    distances = [[(octave_ids[j,i])*abs(np.log2(f.numerator*f.denominator)) for i,f in enumerate(fracs[j])] for j in range(len(fracs))]
    unnorm_weights = 1/np.array(distances)
    weights = unnorm_weights/(unnorm_weights.sum(axis=1).reshape(-1,1))
    

    return torch.tensor(weights)


def log_weighting(offsets):
        vweights = 1.0/torch.log2(offsets.abs().float() + 2)
        return vweights/vweights.sum(dim=-1)


def old_log_weighting(id,MAX,temp=1):
        lookup_table = torch.concat((torch.arange(-id,0),torch.arange(1,MAX-id+1)))
        full = torch.concat((-1*torch.arange(-id,0),torch.arange(1,MAX-id+1)))
        vweights = 1/torch.log2(full/temp)
        vweights = vweights/vweights.sum(dim=-1)
        # ...
        return vweights


#TODO: continue development
def exponential_weighting(id,MAX,temp=1):
    full = torch.concat((-1*torch.arange(-id,0),torch.arange(1,MAX-id+1)))
    vweights = 1/torch.exp(full/temp)
    vweights = vweights/vweights.sum(dim=-1)
    return vweights

