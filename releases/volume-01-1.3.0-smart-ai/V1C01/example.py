# V1C01-SMART01 — Vectors for gemstone and image representations
# Original educational inputs; no real domain decisions.
import numpy as np
a = np.array([3., 4.])
b = np.array([4., 3.])
cosine = (a @ b) / (np.linalg.norm(a)*np.linalg.norm(b))
print(round(cosine, 2))
