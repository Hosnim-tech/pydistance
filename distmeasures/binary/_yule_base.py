# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Shared kernel for the Yule association coefficients.

Yule's Q and Yule's W are the same measure computed on differently scaled terms.
Both take the concordant product ``ad`` and the discordant product ``bc`` and
return ``(P - N) / (P + N)``; Q uses the products directly while W uses their
square roots, which tempers the extremes. Everything below the formula - the
computation modes and the pairwise memory strategy - comes from
:class:`~distmeasures.binary._contingency_base.BinaryContingencyBase`.

Subclasses supply ``name`` and ``_association_terms``; each keeps its formula
and edge-case rules documented so either file can be read against its source.
"""

import numpy as np

from ._contingency_base import BinaryContingencyBase

_EPS = np.finfo(np.float64).eps


class YuleCoefficientBase(BinaryContingencyBase):
    """Common kernel of the Yule association coefficients."""

    #: Human-readable measure name used in the zero-attribute warning.
    display_name = "Yule"

    def __init_subclass__(cls, **kwargs):
        """Derive the zero-attribute warning text from the subclass name."""
        super().__init_subclass__(**kwargs)
        cls.zero_attribute_warning = (
            f"Cannot compute {cls.display_name} similarity with zero attributes. Returning NaN."
        )

    @staticmethod
    def _association_terms(ad: np.ndarray, bc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Map the concordant/discordant products onto the coefficient's terms.

        Args:
            ad: Concordant product a * d
            bc: Discordant product b * c

        Returns:
            Tuple of (positive_term, negative_term)
        """
        raise NotImplementedError

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Evaluate the coefficient; NaN where it is 0/0 (a constant vector).

        Args:
            a: Count of positions where both vectors are 1
            b: Count where the first is 1 and the second 0
            c: Count where the first is 0 and the second 1
            d: Count where both vectors are 0

        Returns:
            Coefficient value(s) in [-1, 1], NaN where undefined
        """
        # float64 throughout so the products below cannot overflow
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        ad = a * d
        bc = b * c
        positive, negative = self._association_terms(ad, bc)
        numerator = positive - negative
        denominator = positive + negative

        # Where both terms vanish the coefficient is 0/0. From counts that
        # happens exactly when one of the two vectors is constant (all 0s or
        # all 1s): there is no variation to associate, so the value is
        # undefined, as for Cole's coefficient and for a Pearson correlation.
        # Identical non-constant vectors give +1 and exact opposites -1 from
        # the formula itself.
        result = np.full_like(numerator, np.nan, dtype=np.float64)
        np.divide(numerator, denominator, out=result, where=np.abs(denominator) > _EPS)
        return np.clip(result, -1.0, 1.0)
