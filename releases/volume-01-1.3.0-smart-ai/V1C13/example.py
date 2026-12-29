# V1C13-SMART01 — Unsupervised representations, clustering and PCA
# Original educational inputs; no real domain decisions.
import numpy as np
from sklearn.decomposition import PCA
X = np.array([[1,1],[2,2],[3,3]],float)
p = PCA(n_components=1).fit(X)
print(np.round(p.explained_variance_ratio_,6))
