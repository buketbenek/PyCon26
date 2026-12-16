import numpy as np
import time

from jacobi_cython import jacobi

N = 8000
ITER = 200

u = np.zeros((N, N), dtype=np.float64)
u[0, :] = 1.0
u[-1, :] = 1.0
u[:, 0] = 1.0
u[:, -1] = 1.0

u_new = u.copy()

start = time.perf_counter()

result = jacobi(u, u_new, ITER)

elapsed = time.perf_counter() - start

print(f"Cython: {elapsed:.3f} s")
print(f"Center value: {result[N//2, N//2]:.6f}")
