# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optional compilation with numba, for the dynamic programs.

The edit distances and the time-series measures fill a table cell by cell,
which is slow in Python. With numba installed (pip install distmeasures[fast])
the cell-by-cell kernels written in this package are compiled; without it,
each measure uses a vectorised numpy formulation of the same recurrence. The
two give the same numbers, and the tests compare them.

Set the environment variable DISTMEASURES_DISABLE_NUMBA=1 to use the numpy
formulation even when numba is installed.
"""

import importlib
import os
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def _load_numba() -> Any:
    if os.environ.get("DISTMEASURES_DISABLE_NUMBA", "").strip() not in {"", "0"}:
        return None
    try:
        # By name: numba is an optional extra, absent where types are checked.
        return importlib.import_module("numba")
    except ImportError:
        return None


_numba = _load_numba()

#: True when kernels decorated with @jit are compiled.
HAVE_NUMBA: bool = _numba is not None


def jit(function: F) -> F:
    """Compile a kernel with numba in nopython mode, or return it unchanged.

    The compiled code is cached on disk (in __pycache__, or a per-user
    directory where that is read-only), so the compilation, a second or so per
    kernel, happens once rather than in every session.

    A decorated kernel must be written in the subset of Python numba compiles:
    loops over numpy arrays of numbers, no Python objects. Callers use it only
    when HAVE_NUMBA is true, and the numpy formulation otherwise, since an
    uncompiled kernel is a plain Python loop.
    """
    if _numba is None:
        return function
    return _numba.njit(cache=True, nogil=True)(function)
