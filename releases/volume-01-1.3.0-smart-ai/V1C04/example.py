# V1C04-SMART01 — Sample estimates in Smart Research
# Original educational inputs; no real domain decisions.
import numpy as np
from scipy.stats import t
x = np.array([48, 52, 49, 51, 50])
h = t.ppf(.975, 4)*x.std(ddof=1)/np.sqrt(5)
print(np.round([x.mean()-h, x.mean()+h], 3))
