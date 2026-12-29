# V1C02-SMART01 — Gradients in an inspectable prediction
# Original educational inputs; no real domain decisions.
x, y, w = 2., 3., 1.
grad = 2*x*(w*x-y)
w = w - 0.1*grad
print(round(w, 2), round((w*x-y)**2, 2))
