# V1C08-SMART01 — Evaluation across different Smart AI domains
# Original educational inputs; no real domain decisions.
from sklearn.metrics import confusion_matrix, roc_auc_score
y = [1,0,1,0,0,1,0,0]
s = [.9,.7,.6,.4,.4,.3,.2,.1]
print(confusion_matrix(y,[v>=.5 for v in s]))
print(round(roc_auc_score(y,s),6))
