# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Shared machinery for the learned metrics that fit a linear map.

LMNN, NCA and RCA are the same metric with three different training routines.
Each one learns a matrix L and then measures

    d(x, y) = ||L(x - y)||,

with M = L^T L kept alongside it as the Mahalanobis form. Everything below the
fitting step - the four computation modes, the shape dispatch, validation,
transform, the accessors and the save/load format - follows from that identity
and was, until this module, written out three times.

A subclass supplies ``fit``, its own ``__init__``, its ``name``, and two
declarations describing what it persists. Anything else it needs it can still
override outright.
"""

from typing import Any, Callable

import numpy as np

from ..base import BaseDistance
from ..utils.learned_utils import (
    as_float_array,
    pairwise_euclidean_in_learned_space,
    validate_axis_for_learned_metric,
)
from ._estimator import MetricEstimator, MetricNotFittedError, checked_rows
from ._persistence import load_arrays, save_arrays


def as_is(value: Any) -> Any:
    """Store a value in the archive unchanged."""
    return value


def scalar(value: Any) -> Any:
    """Unwrap the 0-d array np.load returns for a scalar."""
    return value.item() if isinstance(value, np.ndarray) else value


def absent_as_minus_one(value: int | None) -> int:
    """Encode 'no component limit' as -1.

    Storing None instead puts an object array in the archive, which np.load
    will only read back with allow_pickle, and saved models are pickle-free.
    """
    return -1 if value is None else value


def minus_one_as_absent(value: Any) -> int | None:
    """Decode the -1 sentinel written by absent_as_minus_one."""
    unwrapped = scalar(value)
    return None if unwrapped == -1 else int(unwrapped)


def as_int(value: Any) -> int:
    return int(scalar(value))


def as_float(value: Any) -> float:
    return float(scalar(value))


def as_list(value: Any) -> list:
    return list(value)


def as_array(value: Any) -> np.ndarray:
    return value


class LinearMetricBase(MetricEstimator, BaseDistance):
    """Computation and persistence shared by the linear learned metrics."""

    #: Short label for this metric in the axis-rejection message. It appears in
    #: text callers may match on, so it is the abbreviation, not the class name.
    display_name: str = "Learned metric"

    #: Learned attributes written by save(), mapped to the callable that
    #: restores each one. The archive key is the attribute name without its
    #: trailing underscore, which is the layout of the files this package has
    #: already written.
    state_fields: dict[str, Callable[[Any], Any]] = {}

    #: Constructor arguments carried in the archive so load() can rebuild the
    #: instance with the configuration it was fitted under, as
    #: attribute -> (encode for writing, decode for reading).
    init_fields: dict[str, tuple[Callable[[Any], Any], Callable[[Any], Any]]] = {}

    # Written by each subclass: _is_fitted in __init__, the rest in fit(). They
    # are annotated rather than assigned, so an unfitted instance still carries
    # none of them and _check_is_fitted remains the only gate on reading them.
    _is_fitted: bool
    #: Learned transformation, shape (n_components, n_features).
    L_: np.ndarray
    #: The Mahalanobis matrix it induces, L.T @ L.
    M_: np.ndarray
    #: Width of the training data, which compute() input must match.
    n_features_: int

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearMetricBase":
        """Learn L from labelled data. Supplied by each metric."""
        raise NotImplementedError

    def _check_is_fitted(self) -> None:
        """Refuse to measure anything before a transformation has been learned."""
        if not self._is_fitted:
            raise MetricNotFittedError(
                f"{type(self).__name__} is not fitted. "
                "Call fit(X, y) first before computing distances."
            )

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------

    def compute(
        self,
        x: np.ndarray | list | int | float,
        y: np.ndarray | list | int | float | None = None,
        axis: int = 0
    ) -> float | np.ndarray:
        """
        Compute the learned distance between inputs.

        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like, scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)

        Returns:
            Distance as float or array
        """
        validate_axis_for_learned_metric(axis, self.display_name)
        self._check_is_fitted()

        x = as_float_array(x)

        if y is None:
            return self._compute_pairwise(x, axis)

        y = as_float_array(y)

        self._validate_compute_input(x)
        self._validate_compute_input(y)

        if x.ndim == 1 and y.ndim == 1:
            return self._compute_point_to_point(x, y)
        elif x.ndim == 1 and y.ndim == 2:
            return self._compute_point_to_array(x, y)
        elif x.ndim == 2 and y.ndim == 1:
            # Symmetric, so the point can lead and the result is unchanged.
            return self._compute_point_to_array(y, x)
        elif x.ndim == 2 and y.ndim == 2:
            return self._compute_array_to_array(x, y)
        else:
            raise ValueError(f"Unsupported input shapes: x={x.shape}, y={y.shape}")

    def _validate_compute_input(self, x: np.ndarray) -> None:
        """Check the input carries the number of features L was fitted for."""
        if x.ndim == 1:
            if x.shape[0] != self.n_features_:
                raise ValueError(
                    f"Input has {x.shape[0]} features, expected {self.n_features_}"
                )
        elif x.ndim == 2 and x.shape[1] != self.n_features_:
            raise ValueError(
                f"Input has {x.shape[1]} features, expected {self.n_features_}"
            )

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute the distance between two points."""
        diff = x - y
        L_diff = self.L_ @ diff
        return float(np.sqrt(np.sum(L_diff * L_diff)))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute the distance from one point to each row of an array."""
        diff = array - point[np.newaxis, :]
        L_diff = diff @ self.L_.T
        distances_sq = np.sum(L_diff * L_diff, axis=1)
        return np.sqrt(distances_sq)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute distances row by row between two arrays."""
        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch: x={x.shape}, y={y.shape}")

        diff = x - y
        L_diff = diff @ self.L_.T
        distances_sq = np.sum(L_diff * L_diff, axis=1)
        return np.sqrt(distances_sq)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute the full pairwise distance matrix.

        Args:
            x: Input data
            axis: 1 treats columns as the points to compare

        Returns:
            Pairwise distance matrix
        """
        if x.ndim == 1:
            # A single point, whose only distance is to itself.
            return np.array([[0.0]])

        if axis == 1:
            x = x.T

        self._validate_compute_input(x)

        # Every pair differenced in the learned space, as the point-to-point
        # mode does, rather than expanded as ||a||^2 + ||b||^2 - 2a.b: the
        # expansion cancels, which left self-distances of up to 1e-7 instead
        # of 0 and blurred any two points that are close.
        return pairwise_euclidean_in_learned_space(x @ self.L_.T)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the learned linear transformation to data.

        Maps data into the learned space, where ordinary Euclidean distance
        reproduces this metric: X_new = X @ L^T.

        Args:
            X: Data to transform (n_samples, n_features)

        Returns:
            Transformed data (n_samples, n_components)
        """
        self._check_is_fitted()
        return checked_rows(self, X) @ self.L_.T

    def _transform(self, X: Any) -> np.ndarray:
        """transform() of 2-D rows without scikit-learn's checks, for a metric built on this one."""
        self._check_is_fitted()
        X = as_float_array(X)
        self._validate_compute_input(X)
        return X @ self.L_.T

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_mahalanobis_matrix(self) -> np.ndarray:
        """
        Get the learned Mahalanobis matrix M = L^T L.

        Returns:
            Mahalanobis matrix of shape (n_features, n_features)
        """
        self._check_is_fitted()
        return self.M_.copy()

    def get_transformation_matrix(self) -> np.ndarray:
        """
        Get the learned transformation matrix L.

        Returns:
            Transformation matrix of shape (n_components, n_features)
        """
        self._check_is_fitted()
        return self.L_.copy()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _archive_key(attribute: str) -> str:
        """Archive name for a learned attribute: L_ is stored as L."""
        return attribute.rstrip("_")

    def _to_arrays(self) -> dict[str, Any]:
        """The arrays save() writes, by archive key."""
        self._check_is_fitted()
        payload = {
            self._archive_key(attribute): getattr(self, attribute)
            for attribute in self.state_fields
        }
        for attribute, (encode, _) in self.init_fields.items():
            payload[attribute] = encode(getattr(self, attribute))
        return payload

    @classmethod
    def _from_arrays(cls, data: dict[str, np.ndarray]) -> "LinearMetricBase":
        """A fitted instance rebuilt from the arrays _to_arrays wrote."""
        instance = cls(**{
            attribute: decode(data[attribute])
            for attribute, (_, decode) in cls.init_fields.items()
        })
        for attribute, restore in cls.state_fields.items():
            setattr(instance, attribute, restore(data[cls._archive_key(attribute)]))
        instance.n_features_in_ = instance.L_.shape[1]
        instance._is_fitted = True
        return instance

    def save(self, path: str) -> None:
        """
        Save the learned metric to a file.

        The archive holds plain numeric and string arrays only, so loading it
        never unpickles anything.

        Args:
            path: Path to save file (numpy .npz format, and np.savez appends
                  that suffix if the path does not already carry it)
        """
        save_arrays(path, self._to_arrays())

    @classmethod
    def load(cls, path: str) -> "LinearMetricBase":
        """
        Load a saved metric from file.

        Args:
            path: The path given to save(): .npz is added when the name
                does not end in it, as save() does

        Returns:
            A fitted instance
        """
        return cls._from_arrays(load_arrays(path))
