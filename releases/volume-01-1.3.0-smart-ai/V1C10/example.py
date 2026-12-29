# V1C10-SMART01 — Interpretable linear prediction
# Original educational inputs; no real domain decisions.
import numpy as np
x = [1,2,3,4]; y = [2,3,5,4]
w,b = np.polyfit(x,y,1)
print(round(w,2), round(b,2), round(5*w+b,2))
