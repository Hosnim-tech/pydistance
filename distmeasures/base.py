# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Base abstract class for all distance metrics."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .utils import (
    normalize_input,
    get_computation_mode,
    validate_vectors,
    prepare_axis_computation,
)


class BaseDistance(ABC):
    """Abstract base class for all distance metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the distance metric."""
        pass

    @abstractmethod
    def compute(self, x: Any, y: Any = None,
                axis: int = 0) -> float | np.ndarray:
        """
        Compute distance between inputs (numpy arrays, lists, or scalars only).

        Args:
            x: First input (numpy array, list, or scalar - NO FILES)
            y: Second input (numpy array, list, scalar, or None), optional for pairwise
            axis: Axis along which to compute distances (0=rows/points, 1=columns/features)

        Returns:
            Distance(s) as float or numpy array

        Note:
            File I/O should be handled separately using the io module's prepare_data function.

            There is no **kwargs here, deliberately. Individual metrics add
            their own named parameters - p for Minkowski, weights for Gower,
            cov for Mahalanobis - and 38 of them do. Passing p= to a metric
            that has no p is then a TypeError, not a silently ignored
            argument.

            x and y are Any because what they accept is decided by the metric,
            not by this class. The ten structure metrics take sequences -
            strings, lists, trees, graphs - where the other sixty-four take
            arrays, and no single union covers both: naming the arrays makes
            the structure metrics an incompatible override, naming sequences
            too makes the arithmetic metrics claim inputs that raise. Every
            concrete metric declares its own precise signature, so a direct
            call to one is still type-checked; only a call through a variable
            annotated BaseDistance is not.
        """
        pass

    # ------------------------------------------------------------------
    # Shared routing
    #
    # Concrete metrics implement _compute_point_to_point, _compute_point_to_array,
    # _compute_array_to_array and _compute_pairwise, then delegate their public
    # compute() to _dispatch(). Keeping the routing in one place stops per-file
    # copies of it drifting apart, which is where diagonal-override and
    # broadcasting errors come from.
    # ------------------------------------------------------------------

    if TYPE_CHECKING:
        # _dispatch calls these four; each concrete metric supplies them.
        #
        # They are not abstract methods because every metric narrows the
        # signature - l1_log takes a required epsilon, Minkowski a required p -
        # and a subclass may not narrow a parameter. Declared as
        # Callable[..., Any], the ellipsis accepts any parameter list, so each
        # metric's own signature is the one checked at its call sites. Under
        # TYPE_CHECKING so nothing is created at runtime: a metric that forgets
        # one fails with AttributeError.
        _compute_point_to_point: Callable[..., Any]
        _compute_point_to_array: Callable[..., Any]
        _compute_array_to_array: Callable[..., Any]
        _compute_pairwise: Callable[..., Any]

    #: Value returned when _check_empty reports empty input.
    empty_result = np.nan

    def _check_empty(self, x: np.ndarray, y: np.ndarray | None) -> bool:
        """Hook: return True when the inputs are empty and the metric is undefined.

        A measure of no data is undefined, so by default an empty input gives
        NaN with a UserWarning, the same in every family. Before this was the
        default, empty vectors gave 0.0 (a distance of nothing to nothing) for
        some measures, NaN for others and an exception for the rest.
        """
        from .utils import check_empty_inputs
        return check_empty_inputs(x, y)

    def _prepare(self, x: np.ndarray, y: np.ndarray | None,
                 axis: int, mode: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Hook: validate and convert inputs before routing.

        Runs after the computation mode is known and before any dimension
        checking. Default is a pass-through.
        """
        return x, y

    def _prepare_transposed(self, x: np.ndarray, y: np.ndarray,
                            axis: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
        """Hook: validate inputs after the axis=1 transpose has been applied.

        Some metrics validate per-row properties (a probability vector summing to
        one, say). Under axis=1 the rows to check are the original columns, so the
        check has to run after prepare_axis_computation rather than before.
        Default is a pass-through.
        """
        return x, y

    def dataset_statistics(self, x: Any, y: Any = None, **kwargs: Any) -> dict[str, Any]:
        """The dataset statistics this measure estimates, as keyword arguments for compute().

        Some measures weigh each comparison by statistics of a dataset: the
        covariance for Mahalanobis, the variances for the standardised
        Euclidean distance, category frequencies for several categorical
        measures, value ranges for Gower. Left out, each mode estimates them
        from whatever it was given, so the same pair can score differently in
        different calls. This returns them, estimated once from all rows of x
        and y together, so that every later call can use the same ones.

        Args:
            x: Data, as compute() takes it.
            y: More data from the same population (optional).
            **kwargs: Options of the measure that change the estimate, such as
                ddof for seuclidean.

        Returns:
            A dict to pass on to compute() as keyword arguments; empty for a
            measure that uses no dataset statistics, which is the default.
        """
        return {}

    def _dispatch(self, x: np.ndarray | list | int | float,
                  y: np.ndarray | list | int | float | None = None,
                  axis: int = 0,
                  pairwise_kwargs: dict[str, Any] | None = None,
                  point_kwargs: dict[str, Any] | None = None,
                  **kwargs) -> float | np.ndarray:
        """Route a call to the right _compute_* method, and tidy the result.

        Arguments as for _route. A zero computed as the negative of a zero,
        -log(1) for instance, is IEEE -0.0: equal to 0.0, but printed as -0.0.
        Adding 0.0 turns it into +0.0 and leaves every other value as it is.
        """
        result = self._route(x, y, axis, pairwise_kwargs, point_kwargs, **kwargs)
        if isinstance(result, float):
            return result + 0.0
        if isinstance(result, np.ndarray) and result.dtype.kind == "f":
            # In place where possible: a pairwise matrix can be large, and a
            # copy would double it for a cosmetic fix.
            if result.flags.writeable:
                np.add(result, 0.0, out=result)
            else:
                result = result + 0.0
        return result

    def _route(self, x: np.ndarray | list | int | float,
               y: np.ndarray | list | int | float | None = None,
               axis: int = 0,
               pairwise_kwargs: dict[str, Any] | None = None,
               point_kwargs: dict[str, Any] | None = None,
               **kwargs) -> float | np.ndarray:
        """Route a call to the right _compute_* method for the input shapes.

        Args:
            x: First input, already accepted by the public compute()
            y: Second input, or None to request pairwise mode
            axis: 0 compares rows, 1 compares columns
            pairwise_kwargs: Extra keyword arguments for _compute_pairwise only.
                             Use when a metric's pairwise signature differs from
                             its point-wise one; otherwise **kwargs goes to both.
            point_kwargs: Extra keyword arguments for _compute_point_to_point only,
                          for metrics that accept an argument there which their
                          array-wise methods do not take.
            **kwargs: Metric-specific arguments forwarded to the _compute_* methods

        Returns:
            Whatever the selected _compute_* method returns
        """
        point_kwargs = point_kwargs or {}
        x_norm = normalize_input(x)
        y_norm = None if y is None else normalize_input(y)

        if self._check_empty(x_norm, y_norm):
            return self.empty_result

        mode = get_computation_mode(x_norm, y_norm, axis)
        x_norm, y_norm = self._prepare(x_norm, y_norm, axis, mode)

        if y_norm is None:
            # The same decision as mode == "pairwise": get_computation_mode
            # returns that exactly when y is absent. Written against y so it is
            # visible here that y is a real array from this line on.
            extra = kwargs if pairwise_kwargs is None else pairwise_kwargs
            return self._compute_pairwise(x_norm, axis, **extra)

        x_norm, y_norm = validate_vectors(x_norm, y_norm, axis)
        x_prep, y_prep = prepare_axis_computation(x_norm, y_norm, axis)
        x_prep, y_prep = self._prepare_transposed(x_prep, y_prep, axis, mode)

        if mode in {"point_to_point", "vector_to_vector"}:
            return self._compute_point_to_point(x_prep, y_prep, **point_kwargs, **kwargs)
        elif mode == "point_to_array":
            return self._compute_point_to_array(x_prep, y_prep, **kwargs)
        elif mode == "array_to_point":
            # Symmetric metrics can just swap the arguments so the point comes
            # first. Asymmetric ones (KL divergence, for instance) cannot, since
            # d(X_i, q) is not d(q, X_i); those define _compute_array_to_point.
            handler = getattr(self, "_compute_array_to_point", None)
            if handler is not None:
                return handler(x_prep, y_prep, **kwargs)
            return self._compute_point_to_array(y_prep, x_prep, **kwargs)
        elif mode in {"array_to_array", "column_to_column"}:
            return self._compute_array_to_array(x_prep, y_prep, **kwargs)
        else:
            raise ValueError(f"Unknown computation mode: {mode}")


class BinaryInputMixin:
    """Boolean-conversion prelude shared by the binary measures."""

    def _prepare(self, x, y, axis, mode):
        from .utils import validate_binary_data, to_bool_array
        validate_binary_data(x)
        x = to_bool_array(x)
        if y is not None:
            validate_binary_data(y)
            y = to_bool_array(y)
        return x, y


def stacked_rows(x: Any, y: Any = None) -> np.ndarray:
    """x and y as one 2-D array of rows: the sample dataset statistics come from."""
    from .utils import normalize_input
    return np.vstack([np.atleast_2d(normalize_input(v)) for v in (x, y) if v is not None])


class CategoricalInputMixin:
    """Empty-input and integer-coercion prelude shared by the categorical measures.

    Categories are integer codes, -1 for a missing value, or anything else:
    text, objects, a pandas DataFrame. Those are encoded first, x and y with
    one vocabulary per attribute, None and NaN as missing. The dataset
    statistics of such data (prob_dicts, freq_dicts) are keyed by the
    category values themselves, so that the ones of a training set apply to
    any later data.
    """

    #: Parameters that hold, per attribute, a dict keyed by category.
    _keyed_statistics: tuple[str, ...] = ()

    def _categorical_rows(self, x: Any, y: Any = None) -> np.ndarray:
        """x and y as one array of category codes, validated as compute() validates them."""
        rows, _ = self._prepare(stacked_rows(x, y), None, 0, "pairwise")
        return rows

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """The measure's dataset statistics, from validated code rows."""
        return {}

    def dataset_statistics(self, x: Any, y: Any = None, **kwargs: Any) -> dict[str, Any]:
        """The measure's dataset statistics from all rows of x and y; see BaseDistance."""
        from .utils.tables import (encode_categories, keyed_by_values, materialized,
                                   needs_encoding)
        x, y = materialized(x), materialized(y)
        if not (needs_encoding(x) or needs_encoding(y)):
            return self._statistics_of_codes(self._categorical_rows(x, y))
        cx, cy, vocabularies, _, _ = encode_categories(x, y)
        statistics = self._statistics_of_codes(self._categorical_rows(cx, cy))
        return {name: (keyed_by_values(value, vocabularies)
                       if name in self._keyed_statistics else value)
                for name, value in statistics.items()}

    def _encoded(self, x: Any, y: Any, axis: int, kwargs: dict[str, Any]
                 ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any], bool, bool]:
        """Codes of x and y, one record per row, and kwargs with keyed statistics re-keyed."""
        from .utils.tables import encode_categories, keyed_by_codes
        cx, cy, vocabularies, one_x, one_y = encode_categories(x, y, axis)
        kwargs = {name: (keyed_by_codes(value, vocabularies)
                         if name in self._keyed_statistics and value is not None else value)
                  for name, value in kwargs.items()}
        return cx, cy, kwargs, one_x, one_y

    def _route(self, x: Any, y: Any = None, axis: int = 0, *args: Any, **kwargs: Any) -> Any:
        from .utils.tables import materialized, needs_encoding
        x, y = materialized(x), materialized(y)
        if needs_encoding(x) or needs_encoding(y):
            cx, cy, kwargs, one_x, one_y = self._encoded(x, y, axis, kwargs)
            # One record per row now: axis has done its work.
            x, y, axis = (cx[0] if one_x else cx), (None if cy is None else
                                                    (cy[0] if one_y else cy)), 0
        return super()._route(x, y, axis, *args, **kwargs)  # type: ignore[misc]

    def _prepare_tables(self, X: Any, Y: Any, axis: int, kwargs: dict[str, Any]
                        ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        """For cross_distance and nearest: X and Y encoded together, when they need it."""
        from .utils.tables import needs_encoding
        # cross_distance has read an iterator into a list already.
        if not (needs_encoding(X) or needs_encoding(Y)):
            return None
        cx, cy, kwargs, _, _ = self._encoded(X, Y, axis, kwargs)
        return cx, (cx if cy is None else cy), kwargs

    def _check_empty(self, x: np.ndarray, y: np.ndarray | None) -> bool:
        from .utils import check_empty_categorical_inputs
        return check_empty_categorical_inputs(x, y)

    def _prepare(self, x, y, axis, mode):
        from .utils import validate_categorical_data, to_categorical_array
        validate_categorical_data(x)
        x = to_categorical_array(x)
        if y is not None:
            validate_categorical_data(y)
            y = to_categorical_array(y)
        return x, y
