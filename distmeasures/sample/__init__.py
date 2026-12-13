# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Distances between samples, as draws from distributions.

- The Wasserstein (earth mover's) distance of order p, in one or more variables
- The energy distance
- The maximum mean discrepancy, with a choice of kernel

The distribution family compares two probability vectors over the same
categories; these compare two sets of observations, of any sizes, without
binning them first.
"""

from .energy import EnergyDistance, energy_distance
from .mmd import MMDDistance, mmd_distance
from .wasserstein import WassersteinDistance, wasserstein_distance

__all__ = [
    "WassersteinDistance", "wasserstein_distance",
    "EnergyDistance", "energy_distance",
    "MMDDistance", "mmd_distance",
]
