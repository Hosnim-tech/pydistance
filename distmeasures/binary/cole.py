# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Cole similarity implementation for binary data"""

import numpy as np

from ._contingency_base import BinaryContingencyBase


class ColeSimilarity(BinaryContingencyBase):

    """Memory-efficient Cole similarity metric implementation for binary data.
    Formula: Cole (1949) C7: (ad - bc) / min((a+b)(b+d), (a+c)(c+d)) when ad >= bc, else / min((a+b)(a+c), (b+d)(c+d))

    Implements Cole's coefficient of interspecific association C7, from
    Cole, L. C. (1949), "The Measurement of Interspecific Association",
    Ecology 30(4): 411-424, equations (4), (6) and (7).

    C7 expresses the observed departure from independence, (ad - bc)/n, as a
    fraction of the largest departure that could have occurred given the same
    marginal totals. It therefore answers "what proportion of the association
    that was attainable with these samples was actually realized", and it
    reaches +1 / -1 exactly at the extremes attainable at those marginals.

    Note on a common transcription error:
        Choi et al.'s binary similarity survey lists an "S_COLE" of the form
            sqrt(2)(ad - bc) / sqrt((ad - bc)^2 - (a+b)(a+c)(b+d)(c+d))
        That expression is Cole's C6 (mean square contingency, Cole 1949 p. 416)
        with the sign in the radicand flipped from + to -. As printed it cannot
        be evaluated: (ad - bc)^2 <= (a+b)(a+c)(b+d)(c+d) holds for every 2x2
        table (it is the Cauchy-Schwarz bound that confines the phi coefficient
        to [-1, 1]), so the radicand is never positive. Where it is negative the
        square root is not real; where the bound is attained the radicand is
        zero and the expression divides by zero. An implementation that patches
        those failures with sign(ad - bc) returns only -1, 0 and +1. This class
        implements C7, the coefficient Cole actually proposes, not that
        expression.
    """

    zero_attribute_warning = "Cannot compute Cole similarity with zero attributes. Returning NaN."

    @property
    def name(self) -> str:
        return "cole"

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute Cole's C7 coefficient of interspecific association.

        With the marginals fixed, a is the only free cell and ad - bc = n*a -
        (a+b)(a+c) is linear in a. The extreme values it can reach are therefore

            max(ad - bc) =  min[(a+b)(b+d), (a+c)(c+d)]
            min(ad - bc) = -min[(a+b)(a+c), (b+d)(c+d)]

        and C7 is (ad - bc) divided by whichever extreme lies in the observed
        direction:

            ad >= bc:  C7 = (ad - bc) / min[(a+b)(b+d), (a+c)(c+d)]
            ad <  bc:  C7 = (ad - bc) / min[(a+b)(a+c), (b+d)(c+d)]

        Cole states the positive branch as eq. (4) with denominator (a+b)(b+d),
        under his convention that "Species A" is the less frequent of the two,
        i.e. (a+b) <= (a+c) (p. 417). Taking the minimum makes the coefficient
        independent of which vector is passed first, which the convention would
        otherwise decide. The negative branches, eqs. (6) and (7), already select
        by a <= d, which is exactly the same minimum since
        (a+b) + (a+c) <= n if and only if a <= d.

        Edge case:
        - Denominator 0 (a marginal total is zero, i.e. one input is constant):
          association is undefined and NaN is returned.
        """
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        numerator = a * d - b * c

        # Largest attainable |ad - bc| in each direction at these marginals.
        max_positive = np.minimum((a + b) * (b + d), (a + c) * (c + d))
        max_negative = np.minimum((a + b) * (a + c), (b + d) * (c + d))
        denominator = np.where(numerator >= 0, max_positive, max_negative)

        result = np.full(np.shape(numerator), np.nan, dtype=np.float64)
        valid_mask = denominator > 0
        np.divide(numerator, denominator, out=result, where=valid_mask)

        # Guard only against floating point drift; the ratio is exactly in
        # [-1, 1] by construction.
        return np.clip(result, -1.0, 1.0)


    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Cole's C7 coefficient of interspecific association for binary data.

            ad >= bc:  C7 = (ad - bc) / min[(a+b)(b+d), (a+c)(c+d)]
            ad <  bc:  C7 = (ad - bc) / min[(a+b)(a+c), (b+d)(c+d)]

        Where a, b, c, d are from the 2x2 contingency table:
        - a: both vectors have 1
        - b: x has 1, y has 0
        - c: x has 0, y has 1
        - d: both vectors have 0

        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)

        Returns:
            Similarity as float or array (range: [-1, 1]).
            +1 is the strongest positive association attainable at the observed
            marginal totals, -1 the strongest negative, 0 independence.
            NaN when either input is constant (a marginal total is zero), since
            association is undefined there.

        Examples:
            Cole's own worked example, Table IV (p. 414): a=44, b=23, c=75, d=85
            for L. bacoti against L. hawaiiensis, for which the paper reports
            C7 = +0.278.

            >>> x = np.array([1] * 67 + [0] * 160)
            >>> y = np.array([1] * 44 + [0] * 23 + [1] * 75 + [0] * 85)
            >>> round(ColeSimilarity().compute(x, y), 3)
            0.278
        """
        return self._dispatch(x, y, axis)

def cole_similarity(x: np.ndarray | list | int | float, 
                   y: np.ndarray | list | int | float | None = None, 
                   axis: int = 0) -> float | np.ndarray:
    """
    Compute Cole's coefficient of interspecific association (C7) for binary data.

        ad >= bc:  C7 = (ad - bc) / min[(a+b)(b+d), (a+c)(c+d)]
        ad <  bc:  C7 = (ad - bc) / min[(a+b)(a+c), (b+d)(c+d)]

    Where a, b, c, d are from the 2x2 contingency table:
    - a: both x and y are 1 (1,1)
    - b: x is 1, y is 0 (1,0)
    - c: x is 0, y is 1 (0,1)
    - d: both x and y are 0 (0,0)

    Source: Cole, L. C. (1949), "The Measurement of Interspecific Association",
    Ecology 30(4): 411-424, eqs. (4), (6), (7).

    C7 measures the observed departure from independence as a fraction of the
    largest departure attainable at the observed marginal totals, so its value
    is the proportion of the possible association that was actually realized.

    This implementation automatically chooses between fast broadcasting and
    memory-efficient chunking based on the estimated memory requirements.

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (range: [-1, 1])
        +1 = strongest positive association attainable at these marginals
         0 = independence
        -1 = strongest negative association attainable at these marginals

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).
        Empty inputs return NaN.
        A constant input (all zeros or all ones) makes a marginal total zero,
        leaving association undefined; NaN is returned in that case.
    """
    similarity_calculator = ColeSimilarity()
    return similarity_calculator.compute(x, y, axis)
