import time
import numpy as np
import multiprocessing as mp

N = 8000
ITER = 200
NUM_PROCESSES = 128 #mp.cpu_count()


def worker_jacobi(
    proc_id,
    u,
    ITER,
    q_top_send,
    q_top_recv,
    q_bottom_send,
    q_bottom_recv,
    result_queue,
):
    """
    Worker process operating on its own local slice of grid u.
    Includes 1 extra ghost row at the top and bottom for neighbor data.
    """
    u_new = u.copy()

    for _ in range(ITER):
        # 1. Halo Exchange: Send edge rows and receive ghost rows
        if q_top_send is not None:
            q_top_send.put(u[1, :])

        if q_bottom_send is not None:
            q_bottom_send.put(u[-2, :])

        if q_top_recv is not None:
            u[0, :] = q_top_recv.get()

        if q_bottom_recv is not None:
            u[-1, :] = q_bottom_recv.get()

        # 2. NumPy 5-point stencil on local slice
        u_new[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] +
            u[2:, 1:-1] +
            u[1:-1, :-2] +
            u[1:-1, 2:]
        )

        # 3. Swap local references for next iteration
        u, u_new = u_new, u

    # Send finished sub-grid back (excluding ghost rows)
    result_queue.put((proc_id, u[1:-1, :]))


def main():
    print(f"Running Queue-based Jacobi ({N}x{N} grid, {ITER} iterations) on {NUM_PROCESSES} processes...")

    # Initialize full master grid u
    u = np.zeros((N, N), dtype=np.float64)
    u[0, :] = 1.0
    u[-1, :] = 1.0
    u[:, 0] = 1.0
    u[:, -1] = 1.0

    # Split interior rows across processes
    total_interior_rows = N - 2
    rows_per_proc = total_interior_rows // NUM_PROCESSES
    remainder = total_interior_rows % NUM_PROCESSES

    row_counts = [
        rows_per_proc + (1 if i < remainder else 0) for i in range(NUM_PROCESSES)
    ]

    # Queues for halo communication between adjacent workers
    up_queues = [mp.Queue() for _ in range(NUM_PROCESSES - 1)]
    down_queues = [mp.Queue() for _ in range(NUM_PROCESSES - 1)]

    result_queue = mp.Queue()
    processes = []

    current_row = 1
    start = time.perf_counter()

    # Launch worker processes
    for i in range(NUM_PROCESSES):
        n_rows = row_counts[i]
        
        # Extract sub-grid slice including 1 ghost row above and below
        r_start = current_row - 1
        r_end = current_row + n_rows + 1
        u_slice = u[r_start:r_end, :].copy()

        # Connect top/bottom communication queues
        q_top_send = up_queues[i - 1] if i > 0 else None
        q_top_recv = down_queues[i - 1] if i > 0 else None

        q_bottom_send = down_queues[i] if i < NUM_PROCESSES - 1 else None
        q_bottom_recv = up_queues[i] if i < NUM_PROCESSES - 1 else None

        p = mp.Process(
            target=worker_jacobi,
            args=(
                i,
                u_slice,
                ITER,
                q_top_send,
                q_top_recv,
                q_bottom_send,
                q_bottom_recv,
                result_queue,
            ),
        )
        processes.append(p)
        p.start()
        current_row += n_rows

    # Collect sub-grid results from workers
    results = [None] * NUM_PROCESSES
    for _ in range(NUM_PROCESSES):
        proc_id, slice_data = result_queue.get()
        results[proc_id] = slice_data

    for p in processes:
        p.join()

    # Reconstruct final grid u
    curr_row = 1
    for i in range(NUM_PROCESSES):
        n_rows = row_counts[i]
        u[curr_row : curr_row + n_rows, :] = results[i]
        curr_row += n_rows

    elapsed = time.perf_counter() - start

    print(f"Queue Multiprocessing Time: {elapsed:.3f} s")
    print(f"Center value: {u[N//2, N//2]:.6f}")


if __name__ == "__main__":
    main()
