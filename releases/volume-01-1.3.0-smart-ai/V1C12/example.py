# V1C12-SMART01 — A decision tree and the logic of an ensemble
# Original educational inputs; no real domain decisions.
import numpy as np
y = np.array([0,0,0,1,1,1])
def gini(v):
    p = np.bincount(v,minlength=2)/len(v)
    return 1-p@p
print(gini(y)-.5*gini(y[:3])-.5*gini(y[3:]))
