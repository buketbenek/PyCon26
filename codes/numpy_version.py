import numpy as np
import time

N = 8000
ITER = 200

u = np.zeros((N, N), dtype=np.float64)
u[0, :] = 1.0
u[-1, :] = 1.0
u[:, 0] = 1.0
u[:, -1] = 1.0

u_new = u.copy()

start = time.perf_counter()

for _ in range(ITER):
    u_new[1:-1, 1:-1] = 0.25 * (
        u[:-2, 1:-1] +
        u[2:, 1:-1] +
        u[1:-1, :-2] +
        u[1:-1, 2:]
    )
    u, u_new = u_new, u

elapsed = time.perf_counter() - start

print(f"Sequential NumPy: {elapsed:.3f} s")
print(f"Center value: {u[N//2, N//2]:.6f}")
