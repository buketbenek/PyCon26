import time
import numpy as np
import dask.array as da
from dask.distributed import Client, LocalCluster

N = 8000
ITER = 200
CHUNK_SIZE = 2000  # Split N x N grid into 2000 x 2000 chunks


def jacobi_block(block):
    """
    Local 5-point Jacobi stencil executed on each Dask array chunk.
    The block includes a 1-pixel ghost/halo padding added by map_overlap.
    """
    out = block.copy()
    out[1:-1, 1:-1] = 0.25 * (
        block[:-2, 1:-1] +
        block[2:, 1:-1] +
        block[1:-1, :-2] +
        block[1:-1, 2:]
    )
    return out


def main():
    # Set up local multi-core Dask cluster
    cluster = LocalCluster()
    client = Client(cluster)
    print(f"Dask Dashboard available at: {client.dashboard_link}")

    start_time = time.perf_counter()

    # 1. Initialize master grid
    u = np.zeros((N, N), dtype=np.float64)
    u[0, :] = 1.0
    u[-1, :] = 1.0
    u[:, 0] = 1.0
    u[:, -1] = 1.0

    # 2. Convert to Dask Array with 2D chunking
    dask_u = da.from_array(u, chunks=(CHUNK_SIZE, CHUNK_SIZE))

    # 3. Build Task Graph across ITER steps
    for _ in range(ITER):
        dask_u = da.map_overlap(
            jacobi_block,
            dask_u,
            depth=1,          # 1 ghost pixel on all sides
            boundary=1.0,     # Boundary value padding
            trim=True         # Automatically trim halo pixels after compute
        )

    # 4. Trigger execution (Eager evaluation of task graph)
    final_u = dask_u.compute()

    elapsed = time.perf_counter() - start_time

    print(f"Dask Jacobi Execution Time: {elapsed:.3f} s")
    print(f"Center value: {final_u[N//2, N//2]:.6f}")

    client.close()
    cluster.close()


if __name__ == "__main__":
    main()
