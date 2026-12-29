"""Chapter 6 Information Theory and Signals companion."""
import math
import numpy as np
def entropy_bits(probs): return -sum(p*math.log2(p) for p in probs if p>0)
def dominant_frequencies():
    t=np.arange(800)/800
    y=np.sin(2*np.pi*8*t)+0.5*np.sin(2*np.pi*20*t)
    mag=np.abs(np.fft.rfft(y)); return list(np.argsort(mag)[-2:][::-1])
if __name__=="__main__":
    print(round(entropy_bits([0.5,0.25,0.25]),3)); print(dominant_frequencies())
