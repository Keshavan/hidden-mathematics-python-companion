# V1C09-SMART01 — Which learning problem do we actually have?
# Original educational inputs; no real domain decisions.
q = [0.,0.,0.]
for i,r in enumerate([2.,0.,1.]):
    q[i] += .5*(r-q[i])
print(q)
