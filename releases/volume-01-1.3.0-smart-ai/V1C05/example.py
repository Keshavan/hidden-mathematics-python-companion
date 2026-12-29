# V1C05-SMART01 — Optimisation of complete payable costs
# Original educational inputs; no real domain decisions.
a, b = [7,4,6], [6,5,4]
choices = {'A':sum(a)+2, 'B':sum(b)+3,
           'split':sum(map(min, zip(a,b)))+5}
print(choices, min(choices, key=choices.get))
