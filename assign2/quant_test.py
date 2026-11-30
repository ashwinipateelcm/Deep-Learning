import numpy as np

w = np.array([0.5, -1.2, 0.03, 0.9, -0.4])
bits = 2
qmax = 2**(bits-1) - 1
scale = np.max(np.abs(w)) / qmax
q = np.round(w / scale).astype(np.int8)
w_hat = q * scale
print(q, w_hat, np.abs(w - w_hat).max())
