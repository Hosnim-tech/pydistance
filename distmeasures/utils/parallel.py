# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Computing the rows of a matrix in blocks, serially or with joblib workers."""

from collections.abc import Callable, Iterator

import numpy as np

#: Rows per block when running serially: enough to amortise the per-call
#: overhead, few enough that a block of a wide matrix stays small.
BLOCK_ROWS = 64


def map_chunks(rows_function: Callable[[np.ndarray], np.ndarray], n_rows: int,
               n_jobs: int | None, prefer: str = "threads") -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (row indices, values) for every block of rows of a matrix.

    Args:
        rows_function: Maps an array of row indices to the 2-D block of those rows.
        n_rows: The number of rows.
        n_jobs: None or 1 for a serial loop; otherwise the number of joblib
            workers, -1 for every core.
        prefer: "threads" for numpy work, which releases the GIL; "processes"
            for pure-Python loops, which do not.

    Yields:
        Pairs of an index array and the block for those indices, in order.
    """
    if n_jobs is None or n_jobs == 1:
        for start in range(0, n_rows, BLOCK_ROWS):
            rows = np.arange(start, min(start + BLOCK_ROWS, n_rows))
            yield rows, rows_function(rows)
        return
    from joblib import Parallel, delayed, effective_n_jobs
    blocks = [b for b in np.array_split(np.arange(n_rows), 4 * effective_n_jobs(n_jobs)) if len(b)]
    results = Parallel(n_jobs=n_jobs, prefer=prefer)(delayed(rows_function)(b) for b in blocks)
    for block, values in zip(blocks, results):
        yield block, np.asarray(values)
