# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""What the time-series measures accept, and how they are called.

A time series is a sequence of observations in time order: a 1-D array-like
of n numbers, or a 2-D array-like of n observations of d variables (one row
per time step). Two series may have different lengths but must have the same
number of variables. The rules are those of utils.observations, which the
sample measures share.
"""

from typing import Any

import numpy as np

from ..utils.observations import ObservationsDistance, checked_number

__all__ = ["TimeSeriesDistance", "check_window", "checked_number"]


class TimeSeriesDistance(ObservationsDistance):
    """A measure between two time series, computed by _pair on (n, d) arrays."""

    noun = "time series"
    plural = "series"
    row = "time step"


def check_window(window: Any) -> int:
    """A Sakoe-Chiba window as a band width, NO_BAND for None."""
    from ._kernels import NO_BAND
    if window is None:
        return NO_BAND
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 0:
        raise ValueError(f"window must be None or a non-negative whole number of time "
                         f"steps, got {window!r}")
    return int(window)
