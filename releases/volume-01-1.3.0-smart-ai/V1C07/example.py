# V1C07-SMART01 — A model can memorise and fail
# Original educational inputs; no real domain decisions.
import numpy as np
x = np.linspace(-1,1,15)
y = x + .13*np.random.default_rng(17).normal(size=x.size)
for d in [1,12]:
    w = np.polyfit(x,y,d)
    print(d, round(np.mean((np.polyval(w,x)-y)**2),6))
