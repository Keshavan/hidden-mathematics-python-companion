from chapter06 import entropy_bits,dominant_frequencies
def test_entropy(): assert round(entropy_bits([0.5,0.25,0.25]),3)==1.5
def test_fft(): assert dominant_frequencies()==[8,20]
