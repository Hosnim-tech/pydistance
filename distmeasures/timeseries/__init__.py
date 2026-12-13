# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Distances between time series, of any lengths.

- Dynamic time warping, with an optional Sakoe-Chiba window
- LCSS, the longest common subsequence of real-valued series
- ERP, the edit distance with real penalty
- The discrete Frechet distance

A series is 1-D (n observations) or 2-D (n observations of d variables). The
dynamic programs are compiled with numba when it is installed
(pip install distmeasures[fast]) and run as vectorised numpy otherwise, with
the same results.
"""

from .dtw import DTWDistance, dtw_distance
from .erp import ERPDistance, erp_distance
from .frechet import DiscreteFrechetDistance, discrete_frechet_distance
from .lcss import LCSSDistance, lcss_distance

__all__ = [
    "DTWDistance", "dtw_distance",
    "LCSSDistance", "lcss_distance",
    "ERPDistance", "erp_distance",
    "DiscreteFrechetDistance", "discrete_frechet_distance",
]
