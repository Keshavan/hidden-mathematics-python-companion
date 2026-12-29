# V1C03-SMART01 — Rare-event reasoning in Smart Finance
# Original educational inputs; no real domain decisions.
tp, fp, fn, tn = 9, 50, 1, 940
print('sensitivity', tp/(tp+fn))
print('precision', round(tp/(tp+fp), 6))
