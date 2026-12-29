# V1C11-SMART01 — Classification from measured features
# Original educational inputs; no real domain decisions.
from sklearn.neighbors import KNeighborsClassifier
X = [[0,0],[0,1],[1,0],[4,4],[4,5],[5,4]]
y = [0,0,0,1,1,1]
print(KNeighborsClassifier(n_neighbors=3).fit(X,y).predict([[4,4.5]]))
