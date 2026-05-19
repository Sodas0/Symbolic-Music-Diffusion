import warnings
import numpy as np
from fractions import Fraction

def _get_chord(notes):
    # TODO
    pass

def _get_scale(notes):
    # TODO
    pass



def analyze_harmony(X,window=5,t=None,mode="chord"):
    # Determine the harmonic content of pitches in a certain token window size. 
    # Option 1: For window size K, read all pitches in, match to closest scale/chord
    # Option 2a: For time duration T, read all pitches that start (or end [2b]) in that window
    # Option 3: for a token window size K, determine minimum tokens < K such that all sounding tokens end



    pass



def _melodic_distance(a,b,fundamental=None,min_value=0,max_value=127):
    # for two pitches, return the approximate melodic distance
    # I use the 12-TET formula from Cubarsi, R. (2019).
    # Harmonic distance in intervals and chords. Journal of Mathematics and Music, 13(1), 85–106. https://doi.org/10.1080/17459737.2019.1608600
    # When fundamental is None, we assume "a" is the fundamental and measure distance wrt to b with the above formula. 
    # When fundamental is a different pitch, we have to use the graph...and I don't want to do that so it will be left for future work
    # the min and max values are there fore MIDI-notation adaptibility. Some notations use different pitch values.
    #
    if a > max_value or a < min_value or b > max_value or b < min_value:
        raise(ValueError(f"A and B pitches must be within pitch scale: [{min_value}-{max_value}]. Found: {a,b}"))
    if fundamental is not None:
        warnings.warn("Explicit fundamental is not yet implemented. Assume A is fundamental.")
    
    octave_difference = abs(a-b)//12
    #i=0
    j = abs(b-a) % 12
    b_int = 2**(j/12)
    fraction = Fraction(b_int).limit_denominator(12) 
    # arbitrary choice, doesn't super matter. There is a "human" value but idk and idc what it is. We 
    # just need a decent approximation. The paper cited above shows that humans trained in different schools could make a different choice based
    # on background. Similarly, others could do it by chance or random conditioning. I use the largest example given (and also our n-TNT value of 12)

    p,q = fraction.numerator,fraction.denominator
  
    pass