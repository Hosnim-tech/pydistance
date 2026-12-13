# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tables of records whose columns hold different kinds of values.

Real data is a table: numbers in some columns, categories written as text in
others, gaps here and there. The mixed-data measures and the categorical
measures read such tables directly: a pandas DataFrame (each column's kind
read from its dtype), a numpy array of objects, or a list of records. A
single record is a 1-D sequence or a pandas Series.

pandas is not a dependency: it is used only when the data already is a
DataFrame or Series, in which case it is installed.
"""

import importlib
import math
import sys
from typing import Any

import numpy as np

from .preprocessing import readable_input
from .validation import validate_axis

#: The kinds of column the measures distinguish.
FEATURE_TYPES = ("numeric", "ordinal", "categorical", "binary")


def pandas_kind(values: Any) -> str | None:
    """"frame" for a DataFrame, "series" for a Series, None for anything else."""
    pandas = sys.modules.get("pandas")
    if pandas is None:
        return None
    if isinstance(values, pandas.DataFrame):
        return "frame"
    if isinstance(values, pandas.Series):
        return "series"
    return None


def is_missing(value: Any) -> bool:
    """None, NaN, and pandas' NA and NaT."""
    if value is None:
        return True
    if isinstance(value, float | np.floating):
        return math.isnan(value)
    pandas = sys.modules.get("pandas")
    if pandas is not None:
        try:
            return bool(pandas.isna(value))
        except (TypeError, ValueError):
            return False
    return False


def records(values: Any, axis: int = 0) -> tuple[np.ndarray, bool, list | None]:
    """Values as a 2-D object array with one record per row.

    Returns:
        (table, one_record, columns): one_record is True for a single record
        (1-D input), columns the column names of a DataFrame or the index of
        a Series, else None.
    """
    validate_axis(axis)
    kind = pandas_kind(values)
    if kind == "frame":
        if axis == 1:
            raise ValueError("A DataFrame holds one record per row; axis=1 does not apply.")
        return values.to_numpy(dtype=object), False, list(values.columns)
    if kind == "series":
        return values.to_numpy(dtype=object)[np.newaxis, :], True, list(values.index)
    if isinstance(values, (str, bytes)):
        raise TypeError("A record is a sequence of values, not a single string.")
    # Rejects sparse matrices, and reads an iterator or a deque into a list.
    table = np.array(readable_input(values), dtype=object)
    if table.ndim == 1:
        return table[np.newaxis, :], True, None
    if table.ndim != 2:
        raise ValueError(f"Expected a record (1-D) or a table of records (2-D), got "
                         f"{table.ndim} dimensions")
    return (table.T if axis == 1 else table), False, None


def aligned(table: np.ndarray, columns: list | None, reference: list | None) -> np.ndarray:
    """table with its columns in the order of reference, when both have names."""
    if columns is None or reference is None or columns == reference:
        return table
    if sorted(map(str, columns)) != sorted(map(str, reference)):
        raise ValueError(f"The two tables have different columns: {columns} and {reference}")
    position = {c: i for i, c in enumerate(columns)}
    return table[:, [position[c] for c in reference]]


def dtype_feature_types(frame: Any) -> list[str]:
    """The kind of each column of a DataFrame, read from its dtype.

    Numbers are numeric, an ordered categorical is ordinal, and anything else
    (text, unordered categoricals, booleans) is categorical. Booleans are
    compared as categories, so a shared False is a match; declare such a
    column "binary" for Gower's asymmetric treatment, which ignores it.
    """
    # By name: pandas is optional, absent where types are checked.
    pd = importlib.import_module("pandas")
    types = []
    for name, dtype in frame.dtypes.items():
        if isinstance(dtype, pd.CategoricalDtype):
            types.append("ordinal" if dtype.ordered else "categorical")
        elif pd.api.types.is_bool_dtype(dtype):
            types.append("categorical")
        elif pd.api.types.is_numeric_dtype(dtype):
            types.append("numeric")
        elif pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
            raise TypeError(f"Column {name!r} holds dates or durations; convert it to numbers "
                            "(days since a reference date, say) first.")
        else:
            types.append("categorical")
    return types


def ordered_categories(frame: Any) -> dict[Any, list]:
    """The categories, in order, of each ordered categorical column of a DataFrame, by column."""
    pd = importlib.import_module("pandas")
    return {name: list(dtype.categories) for name, dtype in frame.dtypes.items()
            if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered}


def vocabulary(*columns: np.ndarray) -> dict[Any, int]:
    """One code for each distinct value of the columns, in order of appearance; missing excluded."""
    codes: dict[Any, int] = {}
    for column in columns:
        for value in column:
            if not is_missing(value) and value not in codes:
                codes[value] = len(codes)
    return codes


def encode(column: np.ndarray, codes: dict[Any, int], label: str,
           unseen: float | None = None) -> np.ndarray:
    """Category codes of a column as floats, NaN where missing.

    A value not in codes is given the code unseen, or is an error when unseen
    is None.
    """
    out = np.empty(len(column))
    for i, value in enumerate(column):
        if is_missing(value):
            out[i] = np.nan
        elif value in codes:
            out[i] = codes[value]
        elif unseen is None:
            raise ValueError(f"{label} holds {value!r}, which is not one of its categories "
                             f"{list(codes)}")
        else:
            out[i] = unseen
    return out


def as_numbers(column: np.ndarray, label: str, kind: str = "numeric") -> np.ndarray:
    """A column of numbers as floats, NaN where missing."""
    try:
        # None becomes NaN here; text, and pandas' NA, go the long way.
        return np.asarray(column, dtype=np.float64)
    except (TypeError, ValueError):
        pass
    out = np.empty(len(column))
    for i, value in enumerate(column):
        if is_missing(value):
            out[i] = np.nan
            continue
        try:
            out[i] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{label} is {kind}, but holds {value!r}; declare it "
                             "'categorical' if its values are categories.") from None
    return out


def materialized(values: Any) -> Any:
    """values with an iterator read into a list, so that it can be inspected and then used."""
    if values is None or pandas_kind(values) is not None or isinstance(values, (str, bytes)):
        return values
    return readable_input(values)


def needs_encoding(values: Any) -> bool:
    """Whether categories are given as something other than numbers.

    True for text, objects (None among the codes, say) and pandas objects;
    False for numeric and boolean data, which are codes already. An iterator
    must be read into a list first (materialized).
    """
    if values is None:
        return False
    if pandas_kind(values) is not None or isinstance(values, (str, bytes)):
        return True
    try:
        kind = np.asarray(values).dtype.kind
    except (TypeError, ValueError):
        return False  # ragged input: refused by the usual checks
    return kind in "OUS"


def encode_categories(x: Any, y: Any, axis: int = 0
                      ) -> tuple[np.ndarray, np.ndarray | None, list[dict[Any, int]], bool, bool]:
    """x and y as integer category codes, one record per row, -1 where missing.

    Each attribute has one vocabulary for x and y together, so a value has
    the same code in both. Returns the two code tables (y's None when y is),
    the vocabularies, and whether x and y were single records.
    """
    tx, one_x, names = records(x, axis)
    tables = [tx]
    one_y = False
    if y is not None:
        ty, one_y, names_y = records(y, axis)
        tables.append(aligned(ty, names_y, names))
        if ty.shape[1] != tx.shape[1]:
            raise ValueError(f"The records have different numbers of attributes: "
                             f"{tx.shape[1]} != {ty.shape[1]}")
    vocabularies = [vocabulary(*(t[:, k] for t in tables)) for k in range(tx.shape[1])]
    coded = []
    for table in tables:
        codes = np.empty(table.shape, dtype=np.int64)
        for k, codes_k in enumerate(vocabularies):
            column = encode(table[:, k], codes_k, f"Attribute {k}")
            codes[:, k] = np.where(np.isnan(column), -1, column)
        coded.append(codes)
    return coded[0], (coded[1] if y is not None else None), vocabularies, one_x, one_y


def keyed_by_codes(statistics: Any, vocabularies: list[dict[Any, int]]) -> dict:
    """Per-attribute dicts keyed by category value, re-keyed by this data's codes.

    A category the data does not hold keeps its entry under a code of its
    own, after the data's: measures such as Goodall's sum over every
    category of an attribute. Attributes beyond the data's are kept as they
    are, for the measure to report.
    """
    rekeyed = {}
    for k, by_value in statistics.items():
        if not 0 <= k < len(vocabularies):
            rekeyed[k] = by_value
            continue
        codes, unseen = vocabularies[k], len(vocabularies[k])
        rekeyed[k] = {}
        for value, statistic in by_value.items():
            if value in codes:
                rekeyed[k][codes[value]] = statistic
            else:
                rekeyed[k][unseen] = statistic
                unseen += 1
    return rekeyed


def keyed_by_values(statistics: dict, vocabularies: list[dict[Any, int]]) -> dict:
    """Per-attribute dicts keyed by code, re-keyed by the category values the codes stand for."""
    values = [{code: v for v, code in codes.items()} for codes in vocabularies]
    return {k: {values[k][code]: s for code, s in by_code.items()}
            for k, by_code in statistics.items()}
