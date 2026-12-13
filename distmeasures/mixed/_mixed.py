# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Records with numeric, ordinal, categorical and binary features.

A mixed-data measure combines a per-feature comparison suited to each kind
of value. The records are read by utils.tables (a DataFrame, an object
array, a list of records), every column is turned into numbers once (codes
for categories, under one vocabulary for x and y, NaN for a missing value),
and the measure is evaluated feature by feature on those numbers.

The modes are the usual ones: a record against a record, against a table,
two tables row by row, the pairwise matrix of a table, and cross_distance()
between two tables. Every cell of every mode is computed by the same
element-wise operations in the same order, so the modes agree exactly.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from ..base import BaseDistance
from ..utils.sparse import sparse_modes
from ..utils.tables import (
    FEATURE_TYPES,
    aligned,
    as_numbers,
    dtype_feature_types,
    encode,
    ordered_categories,
    pandas_kind,
    records,
    vocabulary,
)

#: Codes of the feature kinds in the encoded form: an ordinal feature is
#: compared as a number (its rank).
NUMERIC, CATEGORICAL, BINARY = 0, 1, 2
KIND_CODES = {"numeric": NUMERIC, "ordinal": NUMERIC, "categorical": CATEGORICAL,
              "binary": BINARY}

#: Rows of x compared with all of y at once, to bound the memory of a cross matrix.
BLOCK = 256


def resolve_types(feature_types: Any, n_features: int, frames: list, name: str) -> list[str]:
    """The kind of every feature, from feature_types or the dtypes of a DataFrame.

    feature_types may be a list (one kind per feature), a single kind for
    every feature, or, with a DataFrame, a dict that overrides the kinds read
    from its dtypes for some columns.
    """
    frame = next((f for f in frames if pandas_kind(f) == "frame"), None)
    if isinstance(feature_types, str):
        feature_types = [feature_types] * n_features
    if feature_types is None or isinstance(feature_types, dict):
        if frame is None:
            raise ValueError(
                f"{name} needs to know the kind of each feature: pass a pandas DataFrame, "
                f"whose dtypes say it, or feature_types, a list with one of "
                f"{', '.join(FEATURE_TYPES)} per column. For data that is all integer "
                "category codes, gower_categorical is the categorical Gower similarity.")
        inferred = dtype_feature_types(frame)
        columns = list(frame.columns)
        for column, kind in (feature_types or {}).items():
            if column not in columns:
                raise ValueError(f"feature_types names {column!r}, which is not a column")
            inferred[columns.index(column)] = kind
        feature_types = inferred
    feature_types = list(feature_types)
    if len(feature_types) != n_features:
        raise ValueError(f"feature_types has {len(feature_types)} entries for "
                         f"{n_features} features")
    for kind in feature_types:
        if kind not in FEATURE_TYPES:
            raise ValueError(f"Unknown feature type {kind!r}; use one of {', '.join(FEATURE_TYPES)}")
    return feature_types


class Encoder:
    """How the values of one feature become numbers.

    Numbers stay numbers; a category becomes its code in codes, and an ordered
    category its rank. A value missing from codes gets the code unseen, or is
    an error when unseen is None (a rank must be known).
    """

    def __init__(self, kind: str, label: str, codes: dict | None = None,
                 unseen: float | None = None):
        self.kind, self.label, self.codes, self.unseen = kind, label, codes, unseen

    def __call__(self, column: np.ndarray) -> np.ndarray:
        if self.codes is not None:
            return encode(column, self.codes, self.label, self.unseen)
        values = as_numbers(column, self.label, self.kind)
        if self.kind == "binary":
            known = values[~np.isnan(values)]
            if np.any((known != 0) & (known != 1)):
                raise ValueError(f"{self.label} is binary, but holds values other than 0 "
                                 "and 1 (or False and True)")
        return values


def column_label(names: list | None, k: int) -> str:
    return f"Feature {names[k]!r}" if names else f"Feature {k}"


def merged_categories(frames: list) -> dict[Any, list]:
    """The ordered categories of every DataFrame among frames, by column; they must agree."""
    merged: dict[Any, list] = {}
    for frame in frames:
        if pandas_kind(frame) != "frame":
            continue
        for column, categories in ordered_categories(frame).items():
            if merged.setdefault(column, categories) != categories:
                raise ValueError(f"Column {column!r} has different ordered categories in "
                                 f"the two tables: {merged[column]} and {categories}")
    return merged


def encoders_for(kinds: list[str], tables: list[np.ndarray], frames: list,
                 names: list | None, open_vocabulary: bool = False) -> list[Encoder]:
    """An encoder per feature, its categories read from all the tables at once.

    A categorical feature's codes cover every value of every table, so x and
    y share one vocabulary; with open_vocabulary a value seen later gets one
    more code, len(codes), shared by every unseen value. An ordinal feature
    that is an ordered categorical of a DataFrame is ranked by its categories.
    """
    ordered = merged_categories(frames)
    encoders = []
    for k, kind in enumerate(kinds):
        label = column_label(names, k)
        if kind == "categorical":
            codes = vocabulary(*(table[:, k] for table in tables))
            unseen = float(len(codes)) if open_vocabulary else None
            encoders.append(Encoder(kind, label, codes, unseen))
        elif kind == "ordinal" and names and names[k] in ordered:
            ranks = {value: rank for rank, value in enumerate(ordered[names[k]])}
            encoders.append(Encoder(kind, label, ranks))
        else:
            encoders.append(Encoder(kind, label))
    return encoders


def apply_encoders(encoders: list[Encoder], table: np.ndarray) -> np.ndarray:
    out = np.empty(table.shape)
    for k, encoder in enumerate(encoders):
        out[:, k] = encoder(table[:, k])
    return out


def estimate_ranges(kinds: list[str], *tables: np.ndarray) -> np.ndarray:
    """max - min of each numeric or ordinal feature over the rows of all tables; NaN elsewhere."""
    rows = np.vstack(tables)
    ranges = np.full(len(kinds), np.nan)
    for k, kind in enumerate(kinds):
        column = rows[:, k]
        column = column[~np.isnan(column)]
        if KIND_CODES[kind] == NUMERIC and column.size:
            ranges[k] = column.max() - column.min()
    return ranges


def checked_ranges(ranges: Any, kinds: list[str]) -> np.ndarray:
    """ranges as floats: one per feature, finite and >= 0 for the numeric ones."""
    values = np.asarray(ranges, dtype=np.float64)
    if values.shape != (len(kinds),):
        raise ValueError(f"ranges needs one value per feature ({len(kinds)}), got "
                         f"shape {values.shape}")
    numeric = np.array([KIND_CODES[kind] == NUMERIC for kind in kinds], dtype=bool)
    if np.any(~np.isfinite(values[numeric])) or np.any(values[numeric] < 0):
        raise ValueError("The ranges of numeric and ordinal features must be finite and >= 0")
    return values


def scaled_difference(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """|a - b| / scale; for a scale of 0 (a constant feature), 0 when equal and 1 when not."""
    difference = np.abs(a - b)
    if scale > 0:
        return difference / scale
    return (difference != 0).astype(np.float64)


class MixedDistance(BaseDistance):
    """A measure on records of mixed kinds of feature, evaluated feature by feature.

    Subclasses define name, _feature(k, a, b, **params), the contribution of
    feature k for arrays of encoded values a and b that broadcast together,
    as a tuple of arrays, and _combine(totals, **params), the measure from the
    contributions summed over the features.
    """

    _feature: Callable[..., tuple]
    _combine: Callable[..., np.ndarray]

    def _encoders(self, feature_types: Any, tables: list[np.ndarray], frames: list,
                  names: list | None) -> tuple[list[str], list[Encoder]]:
        """The kind and the encoder of each feature (a fitted measure keeps its own)."""
        kinds = resolve_types(feature_types, tables[0].shape[1], frames, self.name)
        return kinds, encoders_for(kinds, tables, frames, names)

    def _reference_columns(self) -> list | None:
        """Column names the tables are put in the order of (a fitted measure's)."""
        return None

    def _tables(self, x: Any, y: Any, axis: int, feature_types: Any
                ) -> tuple[np.ndarray, np.ndarray | None, list[str], bool, bool]:
        """x and y as 2-D float tables, the kind of each feature, and which were single records."""
        tx, one_x, names = records(x, axis)
        reference = self._reference_columns()
        if reference is not None:
            tx, names = aligned(tx, names, reference), (reference if names else None)
        tables, ty, one_y = [tx], None, False
        if y is not None:
            ty, one_y, names_y = records(y, axis)
            ty = aligned(ty, names_y, names or reference)
            names = names or names_y
            if ty.shape[1] != tx.shape[1]:
                raise ValueError(f"The records have different numbers of features: "
                                 f"{tx.shape[1]} != {ty.shape[1]}")
            tables.append(ty)
        kinds, encoders = self._encoders(feature_types, tables, [x, y], names)
        fx = apply_encoders(encoders, tx)
        fy = None if ty is None else apply_encoders(encoders, ty)
        return fx, fy, kinds, one_x, one_y

    def _accumulate(self, a: np.ndarray, b: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        """The measure for values a and b ([..., p] arrays that broadcast together)."""
        totals: Any = None
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in range(a.shape[-1]):
                term = self._feature(k, a[..., k], b[..., k], **params)
                totals = term if totals is None else tuple(t + u for t, u in zip(totals, term))
            return self._combine(totals, **params)

    def _cross(self, x: np.ndarray, y: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        result = np.empty((x.shape[0], y.shape[0]))
        for start in range(0, x.shape[0], BLOCK):
            block = x[start:start + BLOCK]
            result[start:start + BLOCK] = self._accumulate(block[:, np.newaxis, :],
                                                           y[np.newaxis, :, :], params)
        return result

    def _modes(self, fx: np.ndarray, fy: np.ndarray | None, one_x: bool, one_y: bool,
               params: dict[str, Any]) -> Any:
        """The measure in the mode the shapes ask for: a record is 1-D, a table 2-D."""
        result = sparse_modes(fx[0] if one_x else fx,
                              None if fy is None else (fy[0] if one_y else fy), 0,
                              lambda a, b: self._cross(a, b, params),
                              lambda a, b: self._accumulate(a, b, params))
        return result + 0.0

    def _cross_parameters(self, fx: np.ndarray, fy: np.ndarray | None, kinds: list[str],
                          kwargs: dict[str, Any]) -> dict[str, Any]:
        """The keyword arguments _compute_cross takes for these tables."""
        return kwargs

    def _prepare_tables(self, X: Any, Y: Any, axis: int, kwargs: dict[str, Any]
                        ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """X and Y encoded together as 2-D tables, for cross_distance and nearest.

        Y None compares X with itself, its statistics estimated from it once.
        """
        fx, fy, kinds, _, _ = self._tables(X, Y, axis, kwargs.get("feature_types"))
        return fx, (fx if fy is None else fy), self._cross_parameters(fx, fy, kinds, kwargs)


class RangeScaledDistance(MixedDistance):
    """A mixed measure that scales numeric differences by each feature's range.

    The ranges are a dataset statistic: estimated from x and y together when
    not given, and returned by dataset_statistics() to fix them to a
    training set.
    """

    def _parameters(self, fx: np.ndarray, fy: np.ndarray | None, kinds: list[str],
                    ranges: Any, single_pair: bool) -> dict[str, Any]:
        if ranges is None:
            numeric = any(KIND_CODES[kind] == NUMERIC for kind in kinds)
            if single_pair and numeric:
                warnings.warn(
                    f"{self.name}: the ranges of the numeric features were estimated from "
                    "the two records alone, so each counts 0 when equal and 1 when not. "
                    f"Pass ranges, from dataset_statistics('{self.name}', data), to scale "
                    "them by the ranges of a dataset.", UserWarning, stacklevel=4)
            ranges = estimate_ranges(kinds, fx, *([] if fy is None else [fy]))
        else:
            ranges = checked_ranges(ranges, kinds)
        return {"kinds": [KIND_CODES[kind] for kind in kinds], "ranges": ranges}

    def dataset_statistics(self, x: Any, y: Any = None, feature_types: Any = None,
                           axis: int = 0, **kwargs: Any) -> dict[str, Any]:
        """{"ranges": ...}: the range of each numeric or ordinal feature over x and y.

        NaN for the categorical and binary features, which have none.
        """
        fx, fy, kinds, _, _ = self._tables(x, y, axis, feature_types)
        return {"ranges": estimate_ranges(kinds, fx, *([] if fy is None else [fy]))}

    def _cross_parameters(self, fx: np.ndarray, fy: np.ndarray | None, kinds: list[str],
                          kwargs: dict[str, Any]) -> dict[str, Any]:
        ranges = kwargs.get("ranges")
        if ranges is None:
            ranges = estimate_ranges(kinds, fx, *([] if fy is None else [fy]))
        else:
            ranges = checked_ranges(ranges, kinds)
        return {**kwargs, "feature_types": kinds, "ranges": ranges}
