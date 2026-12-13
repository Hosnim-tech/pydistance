# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Standardized Euclidean distance implementation (seuclidean)."""

from typing import Any

import numpy as np
import warnings
from ..base import BaseDistance, stacked_rows
from ..utils import (
    normalize_input,
    get_computation_mode,
    validate_vectors,
    prepare_axis_computation,
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
    check_empty_inputs,
)


class StandardizedEuclideanDistance(BaseDistance):
    """
    Standardized Euclidean distance (a.k.a. seuclidean).

        Formula: d(x, y) = sqrt( sum_i ( (x_i - y_i)^2 / V_i ) )

    where V is the per-feature variance vector.

    If V is not provided, it is estimated from data depending on mode:
    - pairwise: from x
    - point_to_array / array_to_point: from the array side
    - array_to_array / column_to_column: from vstack([x, y])
    - point_to_point: two points are no sample, so unit variances are used
      (Euclidean distance) with a UserWarning; pass V
    """

    @property
    def name(self) -> str:
        return "seuclidean"

    def dataset_statistics(self, x: Any, y: Any = None, ddof: int = 0,
                           **kwargs: Any) -> dict[str, Any]:
        """V, the per-feature variances, estimated once from all rows of x and y."""
        return {"V": self._estimate_V(stacked_rows(x, y).astype(np.float64), ddof)}

    def compute(
        self,
        x: np.ndarray | list | int | float,
        y: np.ndarray | list | int | float | None = None,
        axis: int = 0,
        V: np.ndarray | list | None = None,
        ddof: int = 0,
    ) -> float | np.ndarray:
        # Each input is normalised once: an iterator can be read only once.
        x_norm = normalize_input(x)
        y_norm = None if y is None else normalize_input(y)
        if check_empty_inputs(x_norm, y_norm):
            return np.nan
        mode = get_computation_mode(x_norm, y_norm, axis)

        if y_norm is None:
            # The same decision as mode == "pairwise": that is the first thing
            # get_computation_mode tests, and the only case it returns it for.
            return self._compute_pairwise(x_norm, axis, V, ddof)

        x_norm, y_norm = validate_vectors(x_norm, y_norm, axis)
        x_prep, y_prep = prepare_axis_computation(x_norm, y_norm, axis)

        if mode in {"point_to_point", "vector_to_vector"}:
            v = self._get_variances(x_prep[np.newaxis, :], y_prep[np.newaxis, :], mode, V, ddof)
            return self._compute_point_to_point(x_prep, y_prep, v)
        if mode == "point_to_array":
            v = self._get_variances(x_prep, y_prep, mode, V, ddof)
            return self._compute_point_to_array(x_prep, y_prep, v)
        if mode == "array_to_point":
            v = self._get_variances(y_prep, x_prep, "point_to_array", V, ddof)
            return self._compute_point_to_array(y_prep, x_prep, v)
        if mode in {"array_to_array", "column_to_column"}:
            v = self._get_variances(x_prep, y_prep, mode, V, ddof)
            return self._compute_array_to_array(x_prep, y_prep, v)

        raise ValueError(f"Unknown computation mode: {mode}")

    def _validate_V(self, V: np.ndarray, n_features: int) -> np.ndarray:
        V = np.asarray(V, dtype=float)
        if V.ndim != 1:
            raise ValueError("V must be a 1D array of variances")
        if V.shape[0] != n_features:
            raise ValueError(f"V length {V.shape[0]} must match number of features {n_features}")
        if np.any(V < 0):
            raise ValueError("V must contain non-negative variances")
        return V

    def _estimate_V(self, data: np.ndarray, ddof: int) -> np.ndarray:
        if data.ndim != 2:
            raise ValueError("Need 2D data to estimate variances")
        if data.shape[0] < 2 and ddof > 0:
            raise ValueError("Need at least 2 samples to estimate variances with ddof>0")
        return np.var(data, axis=0, ddof=ddof)

    def _get_variances(
        self,
        x: np.ndarray,
        y: np.ndarray | None,
        mode: str,
        V: np.ndarray | list | None,
        ddof: int,
    ) -> np.ndarray:
        # Determine feature count
        n_features = x.shape[0] if x.ndim == 1 else x.shape[-1]

        if V is not None:
            return self._validate_V(np.asarray(V), n_features)

        # Estimate variances from appropriate data
        if mode == "point_to_array":
            data_for_var = y if (y is not None and y.ndim == 2) else x
            return self._estimate_V(np.asarray(data_for_var, dtype=float), ddof)

        if mode in {"array_to_array", "column_to_column", "pairwise"}:
            # Pairwise has only one array, and it is the right sample to
            # standardise by. Without this, "pairwise" fell through to the
            # point-to-point branch below and raised for its missing y, so a
            # plain get_distance("seuclidean", X) could not run at all.
            if y is None:
                return self._estimate_V(np.asarray(x, dtype=float), ddof)
            data_for_var = np.vstack([x, y])
            return self._estimate_V(np.asarray(data_for_var, dtype=float), ddof)

        # point_to_point: two points are no sample to estimate variances from.
        # Their own variance makes every differing feature contribute exactly
        # 4, so the result was 2*sqrt(k) for k differing features whatever the
        # data. Unit variances instead, with a warning - as Mahalanobis falls
        # back to the identity matrix.
        warnings.warn(
            "Point-to-point standardized Euclidean distance without V. "
            "Using unit variances (equivalent to Euclidean distance); pass the "
            "per-feature variances of your dataset as V.",
            UserWarning,
            stacklevel=4,
        )
        return np.ones(n_features)

    @staticmethod
    def _scaled_squared_sum(diff: np.ndarray, V: np.ndarray) -> float | np.ndarray:
        diff2 = diff * diff

        zero_var = V == 0
        if np.any(zero_var):
            with np.errstate(divide="ignore", invalid="ignore"):
                contrib = np.where(
                    zero_var,
                    np.where(diff2 == 0, 0.0, np.inf),
                    diff2 / V,
                )
        else:
            contrib = diff2 / V

        if diff.ndim == 1:
            return float(np.sum(contrib))
        return np.sum(contrib, axis=1)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, V: np.ndarray) -> float:
        diff = x - y
        s = self._scaled_squared_sum(diff, V)
        return float(np.sqrt(s))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray, V: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        diff = array - point[np.newaxis, :]
        s = self._scaled_squared_sum(diff, V)
        return np.sqrt(s)

    # Returns a float for two vectors and an array for two stacks; dispatch
    # sends a 1-D pair to point-to-point, so the float arm is reached only by
    # a direct call - but it is reached, and the signature has to admit it.
    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray, V: np.ndarray) -> float | np.ndarray:
        validate_array_shapes(x, y)
        diff = x - y
        if x.ndim == 2:
            s = self._scaled_squared_sum(diff, V)
            return np.sqrt(s)
        s = self._scaled_squared_sum(diff, V)
        return float(np.sqrt(s))

    def _compute_pairwise(
        self,
        x: np.ndarray,
        axis: int = 0,
        V: np.ndarray | list | None = None,
        ddof: int = 0,
    ) -> np.ndarray:
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[0.0]])

        n_samples, n_features = x.shape
        v = self._get_variances(x, None, "pairwise", V, ddof)

        if np.any(v == 0):
            warnings.warn(
                "Some variance components are zero; standardized Euclidean distance may be infinite for non-zero differences in those dimensions.",
                UserWarning,
                stacklevel=3,
            )

        strategy, _params = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x, v)

        self._current_V = v
        try:
            return memory_efficient_pairwise(
                data=x,
                point_distance_func=self._point_to_array_distance_func,
                max_memory_gb=2.0,
                use_symmetry=True,
            )
        finally:
            if hasattr(self, "_current_V"):
                delattr(self, "_current_V")

    def _compute_pairwise_broadcasting(self, x: np.ndarray, V: np.ndarray) -> np.ndarray:
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]
        diff = x_expanded - x_broadcasted
        diff2 = diff * diff

        zero_var = V == 0
        if np.any(zero_var):
            with np.errstate(divide="ignore", invalid="ignore"):
                contrib = np.where(zero_var, np.where(diff2 == 0, 0.0, np.inf), diff2 / V)
        else:
            contrib = diff2 / V

        return np.sqrt(np.sum(contrib, axis=2))

    def _point_to_array_distance_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        if point.ndim == 1:
            point = point[np.newaxis, :]
        V = getattr(self, "_current_V", None)
        if V is None:
            raise RuntimeError("Variance vector not available for distance computation")

        diff = array - point
        s = self._scaled_squared_sum(diff, V)
        return np.sqrt(s)


def seuclidean_distance(
    x: np.ndarray | list | int | float,
    y: np.ndarray | list | int | float | None = None,
    axis: int = 0,
    V: np.ndarray | list | None = None,
    ddof: int = 0,
) -> float | np.ndarray:
    """Convenience wrapper for standardized Euclidean distance."""
    return StandardizedEuclideanDistance().compute(x, y, axis=axis, V=V, ddof=ddof)

