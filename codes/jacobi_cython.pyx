# cython: boundscheck=False, wraparound=False, cdivision=True

import numpy as np
cimport numpy as np

def jacobi(np.ndarray[np.float64_t, ndim=2] u,
           np.ndarray[np.float64_t, ndim=2] u_new,
           int iterations):

    cdef int n = u.shape[0]
    cdef int i, j, it
    cdef double[:, :] U = u
    cdef double[:, :] Unew = u_new
    cdef double[:, :] tmp

    for it in range(iterations):
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                Unew[i, j] = 0.25 * (
                    U[i - 1, j] +
                    U[i + 1, j] +
                    U[i, j - 1] +
                    U[i, j + 1]
                )

        tmp = U
        U = Unew
        Unew = tmp

    return np.asarray(U)
