import time
import numpy as np
from mpi4py import MPI

# Global Constants
N = 8000
ITER = 200

def main():
    # 1. Initialize MPI Communicator
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        print(f"Running mpi4py Jacobi ({N}x{N} grid, {ITER} iterations) across {size} MPI processes...")

    # 2. Domain Decomposition: Calculate row distribution across processes
    total_interior_rows = N - 2
    rows_per_rank = total_interior_rows // size
    remainder = total_interior_rows % size

    # Determine exact interior row counts for each rank
    counts = [rows_per_rank + (1 if r < remainder else 0) for r in range(size)]
    local_nrows = counts[rank]

    # Allocate local sub-grid with 1 top ghost row and 1 bottom ghost row
    u = np.zeros((local_nrows + 2, N), dtype=np.float64)

    # Apply Boundary Conditions
    # Left and Right vertical boundaries for local slice
    u[:, 0] = 1.0
    u[:, -1] = 1.0

    # Top boundary condition (applied only to rank 0's top ghost row)
    if rank == 0:
        u[0, :] = 1.0

    # Bottom boundary condition (applied only to the last rank's bottom ghost row)
    if rank == size - 1:
        u[-1, :] = 1.0

    u_new = u.copy()

    # Determine neighboring ranks
    top_neighbor = rank - 1 if rank > 0 else MPI.PROC_NULL
    bottom_neighbor = rank + 1 if rank < size - 1 else MPI.PROC_NULL

    # Barrier synchronization before starting benchmark timer
    comm.Barrier()
    start_time = time.perf_counter()

    # 3. Main Jacobi Compute Loop
    for _ in range(ITER):
        # Step A: Halo Exchange using MPI.COMM_WORLD.Sendrecv
        # Send top inner row (row 1) up, receive into bottom ghost row (row -1) from bottom neighbor
        comm.Sendrecv(
            sendbuf=u[1, :], dest=top_neighbor,
            recvbuf=u[-1, :], source=bottom_neighbor
        )

        # Send bottom inner row (row -2) down, receive into top ghost row (row 0) from top neighbor
        comm.Sendrecv(
            sendbuf=u[-2, :], dest=bottom_neighbor,
            recvbuf=u[0, :], source=top_neighbor
        )

        # Step B: Vectorized 5-point Stencil Update
        u_new[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] +
            u[2:, 1:-1] +
            u[1:-1, :-2] +
            u[1:-1, 2:]
        )

        # Step C: Pointer Swap
        u, u_new = u_new, u

    comm.Barrier()
    elapsed_time = time.perf_counter() - start_time

    # 4. Gather Sub-grids to Rank 0 using Gatherv
    # Send counts and displacements (in total element numbers)
    send_counts = np.array([c * N for c in counts], dtype=int)
    displacements = np.array([sum(counts[:r]) * N for r in range(size)], dtype=int)

    final_u = None
    if rank == 0:
        final_u = np.zeros((N, N), dtype=np.float64)
        # Re-apply global top and bottom boundary rows
        final_u[0, :] = 1.0
        final_u[-1, :] = 1.0

    # Inner region to gather (excluding top and bottom ghost rows)
    send_data = u[1:-1, :]

    # Perform collective gather into rank 0's interior buffer
    comm.Gatherv(
        sendbuf=send_data,
        recvbuf=(final_u[1:-1, :] if rank == 0 else None, send_counts, displacements, MPI.DOUBLE),
        root=0
    )

    # Output benchmark results from Rank 0
    if rank == 0:
        print(f"MPI Execution Time: {elapsed_time:.3f} s")
        print(f"Center value: {final_u[N // 2, N // 2]:.6f}")

if __name__ == "__main__":
    main()
