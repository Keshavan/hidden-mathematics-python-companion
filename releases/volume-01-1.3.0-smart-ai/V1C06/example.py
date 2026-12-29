# V1C06-SMART01 — Information in speech and music
# Original educational inputs; no real domain decisions.
import numpy as np
fs = 8000
x = np.sin(2*np.pi*440*np.arange(fs)/fs)
f = np.fft.rfftfreq(len(x), 1/fs)
print(f[np.abs(np.fft.rfft(x)).argmax()])
