import numpy as np
import time
from numba import njit, prange

N = 8000
ITER = 200

@njit(parallel=True, fastmath=True)
def jacobi(u, u_new, iterations):
    n = u.shape[0]

    for _ in range(iterations):
        # Parallelize over rows
        for i in prange(1, n - 1):
            for j in range(1, n - 1):
                u_new[i, j] = 0.25 * (
                    u[i - 1, j] +
                    u[i + 1, j] +
                    u[i, j - 1] +
                    u[i, j + 1]
                )

        # Swap arrays
        tmp = u
        u = u_new
        u_new = tmp

    return u

# Initialize grid
u = np.zeros((N, N), dtype=np.float64)
u[0, :] = 1.0
u[-1, :] = 1.0
u[:, 0] = 1.0
u[:, -1] = 1.0

u_new = u.copy()

# First call includes compilation time
print("Compiling...")
jacobi(u, u_new, 1)

# Reinitialize
u = np.zeros((N, N), dtype=np.float64)
u[0, :] = 1.0
u[-1, :] = 1.0
u[:, 0] = 1.0
u[:, -1] = 1.0
u_new = u.copy()

start = time.perf_counter()

result = jacobi(u, u_new, ITER)

elapsed = time.perf_counter() - start

print(f"Numba parallel: {elapsed:.3f} s")
print(f"Center value: {result[N//2, N//2]:.6f}")
