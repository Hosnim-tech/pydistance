# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""File I/O utilities for loading data from various file formats."""

import numpy as np
from pathlib import Path
from typing import cast


def _encode_column(col_data, normalize=None):
    """
    Encode one column of categorical values to integer codes.

    Codes are assigned in order of first appearance. Missing values are encoded
    as -1 and are kept out of the mapping.

    Args:
        col_data: Iterable of raw values for a single column
        normalize: Optional callable turning a raw value into its comparison
            string. Used when reading object arrays, where a value may be None
            or carry surrounding whitespace; file readers pass already-stripped
            strings and leave this as None.

    Returns:
        Tuple of (encoded_array, mapping)
    """
    values = list(col_data) if normalize is None else [normalize(v) for v in col_data]

    seen = set()
    unique_vals = []
    for val in values:
        if val not in seen and val != "":
            unique_vals.append(val)
            seen.add(val)

    mapping = {val: i for i, val in enumerate(unique_vals)}
    encoded = np.array([mapping[val] if val != "" else -1 for val in values])
    return encoded, mapping


def _encode_columns(raw_data, normalize=None):
    """
    Encode every column of a categorical array.

    A single column (whether 1-D or shape (n, 1)) collapses to a flat result and
    a bare mapping; multi-column input yields a 2-D result and a mapping keyed by
    column index.

    Args:
        raw_data: Raw categorical array
        normalize: Optional per-value normalizer, see :func:`_encode_column`

    Returns:
        Tuple of (encoded_data, mapping)
    """
    if raw_data.ndim == 1 or raw_data.shape[1] == 1:
        return _encode_column(raw_data.flatten(), normalize)

    encoded = np.zeros(raw_data.shape, dtype=int)
    mapping = {}
    for col in range(raw_data.shape[1]):
        encoded[:, col], mapping[col] = _encode_column(raw_data[:, col], normalize)
    return encoded, mapping


def _looks_encoded(arr: np.ndarray) -> bool:
    """
    Report whether an array already holds integer category codes.

    True for integer dtypes, and for object arrays whose entries are all
    integers or integer-looking strings (including the empty string, which
    stands for a missing value).

    Args:
        arr: Array to inspect

    Returns:
        True if the array needs no further encoding
    """
    if arr.dtype.kind in ('i', 'u'):
        return True
    return arr.dtype == object and all(
        isinstance(val, (int, np.integer))
        or (isinstance(val, str) and (val.lstrip('-').isdigit() or val == ''))
        for val in arr.flat
    )


def _categorical_form(value, param_name: str) -> tuple[str, np.ndarray | str | Path] | None:
    """
    Classify one categorical input without encoding it.

    Returns:
        None when value was None, otherwise a tuple of (form, payload) where
        form is ``"encoded"`` (integer codes, payload is the int array),
        ``"file"`` (payload is the path) or ``"raw"`` (payload is the
        string/object array).

        One optional tuple rather than a tuple of two optionals: the pair is
        absent or present together, and unpacking it only after the None check
        is what lets the payload be read below without re-testing it.

    Raises:
        TypeError: If value is not an array, filepath or None
    """
    if value is None:
        return None

    if isinstance(value, (str, Path)):
        return "file", value

    if isinstance(value, np.ndarray):
        if _looks_encoded(value):
            return "encoded", (value.astype(int) if value.dtype != int else value)
        return "raw", value

    expected = "numpy array or file path" if param_name == "x" else "numpy array, file path, or None"
    raise TypeError(f"{param_name} must be {expected}, got {type(value)}")


def _categorical_rows(form: str, value, **kwargs) -> np.ndarray:
    """
    Bring one unencoded categorical input to a 2-D object array of
    comparison strings, so two inputs can be stacked and encoded together.

    A file is read as-is (cells are stripped on read); a raw array is put
    through the same normalization :func:`encode_categorical_data` applies,
    so each input's values are exactly the strings its single-input path
    would have compared. A 1-D raw array is one record over its attributes,
    which is what the point-to-point mode receives, so it becomes one row.
    """
    if form == "file":
        return _load_categorical_rows(value, **kwargs)

    def normalize(val):
        """Object arrays may hold None or padded strings; both mean missing."""
        val_str = str(val).strip() if val is not None else ""
        return "" if val_str == "None" else val_str

    raw = np.atleast_2d(value)
    return np.array([[normalize(v) for v in row] for row in raw], dtype=object)


def _resolve_distribution(value, param_name: str, normalize: bool, epsilon: float):
    """
    Resolve one distribution input to a float array, optionally normalized.

    Accepts a path to load, or an array/list to convert. Shared by
    :func:`prepare_distribution_data` so x and y are treated identically.

    Args:
        value: Filepath, array, list, or None
        param_name: Name of the parameter, used in the type error message
        normalize: Whether to normalize to sum to 1
        epsilon: Smoothing added before normalization

    Returns:
        Float array, or None when value is None

    Raises:
        TypeError: If value is not an array, list, filepath or None
    """
    if value is None:
        return None

    if isinstance(value, (str, Path)):
        return load_distribution_data(value, normalize=normalize, epsilon=epsilon)

    if isinstance(value, (np.ndarray, list)):
        array = np.asarray(value, dtype=float)
        if not normalize:
            return array
        from .utils.distribution_utils import normalize_distribution as _normalize
        # A 1-D input is a single distribution; 2-D is a stack of row-wise ones.
        if array.ndim == 1:
            return _normalize(array, epsilon=epsilon)
        return _normalize(array, axis=1, epsilon=epsilon)

    expected = "numpy array, list, or file path" if param_name == "x" \
        else "numpy array, list, file path, or None"
    raise TypeError(f"{param_name} must be {expected}, got {type(value)}")


def load_data(filepath: str | Path) -> np.ndarray:
    """
    Load data from file (CSV, NPY, etc.) with automatic header detection.
    
    Args:
        filepath: Path to the data file
        
    Returns:
        numpy array with numeric data, never 0-dimensional: a file holding a
        single value gives shape (1,), a single row or a single column gives
        a 1-D array, and anything else a 2-D array
        
    Raises:
        ValueError: If the file cannot be parsed as a rectangular table of
            numbers, including when its rows have different numbers of fields
        
    Supports:
        - .npy files (numpy binary)
        - .csv files (with or without headers)
        - .txt files (with or without headers)
    """
    filepath = Path(filepath)
    # Compared case-insensitively: Windows treats DATA.CSV and data.csv as the
    # same file, Explorer hides the extension, and exports from older tools
    # are often upper-case. A case-sensitive check refused them as unsupported.
    suffix = filepath.suffix.lower()

    if suffix == '.npy':
        return np.atleast_1d(np.load(filepath))

    if suffix not in ('.csv', '.txt'):
        raise ValueError(f"Unsupported file format: {filepath.suffix}")

    # Ordered parse attempts. Comma is tried first with and then without a
    # header row, which is the overwhelmingly common case; the remaining
    # delimiters are tried header-first for the same reason.
    attempts = [(',', 0), (',', 1)]
    attempts += [(delimiter, 1) for delimiter in (';', '\t', ' ')]
    attempts += [(delimiter, 0) for delimiter in (';', '\t', ' ')]

    # Decoded once, the same way on every platform. Left to itself np.loadtxt
    # decodes in the locale encoding (cp1252 on Windows, ASCII under LC_ALL=C)
    # and keeps a UTF-8 byte-order mark inside the first number, so a
    # headerless file saved as Excel's 'CSV UTF-8' lost its first row. Numbers
    # are ASCII in every encoding; only a header can hold anything else, and a
    # header is skipped, so undecodable bytes are replaced rather than fatal.
    lines = filepath.read_bytes().decode("utf-8-sig", errors="replace").splitlines()

    # A first line that reads as numbers under any of the delimiters is data,
    # never a header. Asking only under the delimiter being tried let a ragged
    # file through: "1,2" then "3" fails with commas, and with semicolons
    # "1,2" is one non-numeric field, so it was skipped as a header and the
    # file loaded as the single value 3.
    first_line_is_data = any(_is_numeric_line(lines[0], d) for d in (',', ';', '\t', ' ')) if lines else False

    for delimiter, skiprows in attempts:
        if skiprows and first_line_is_data:
            continue
        try:
            # ndmin=1: a file holding one number is still a file of data, and
            # a 0-d array is not something any metric accepts.
            return np.loadtxt(lines, delimiter=delimiter, skiprows=skiprows, ndmin=1)
        except ValueError:
            continue

    widths = _field_counts(lines)
    if len(widths) > 1:
        raise ValueError(
            f"Could not parse file {filepath}: its rows have different numbers "
            f"of fields ({', '.join(str(w) for w in sorted(widths))})."
        )
    raise ValueError(f"Could not parse file {filepath}. Check format and delimiters.")


def _is_numeric_line(line: str, delimiter: str) -> bool:
    """Whether a line reads as numbers when split on the given delimiter."""
    line = line.strip()
    if not line:
        return False
    fields = line.split(delimiter) if delimiter != ' ' else line.split()
    try:
        [float(field) for field in fields if field != ""]
    except ValueError:
        return False
    return True


def _field_counts(lines: list[str]) -> set[int]:
    """Distinct field counts over the non-empty lines.

    Counted under each delimiter the file contains. If any one of them splits
    every row into the same number of fields, two or more, the rows are not
    ragged and that single count is returned: a file of 1;2,5 rows has decimal
    commas, not rows of different widths. Otherwise the counts under the
    likeliest delimiter.
    """
    body = [line for line in lines if line.strip()]
    candidates = [{len(line.split(delimiter)) for line in body}
                  for delimiter in (',', ';', '\t')
                  if any(delimiter in line for line in body)]
    candidates.append({len(line.split()) for line in body})
    return next((counts for counts in candidates if len(counts) == 1 and min(counts) > 1),
                candidates[0])


def load_categorical_data(filepath: str | Path, 
                         skip_header: bool = True,
                         delimiter: str = ',',
                         encoding: str = 'utf-8-sig') -> tuple[np.ndarray, dict]:
    """
    Load categorical data and encode to integers, with missing values handled.

    Args:
        filepath: Path to categorical data file
        skip_header: Whether to skip first row (default: True)
        delimiter: Column separator (default: ',')
        encoding: Text encoding of the file (default: 'utf-8-sig', which is
            UTF-8 with or without a byte-order mark). A CSV saved by Excel on
            Windows as 'CSV (Comma delimited)' is usually 'cp1252'.

    Returns:
        Tuple of (encoded_data, category_mapping):
        - encoded_data: Integer-encoded data (missing values as -1)
        - category_mapping: Dict mapping original values to codes
          (missing values are not included in the mapping)

    Missing value handling:
        - Empty cells are treated as missing and encoded as -1.
        - Missing values do not appear in the category mapping.
    """
    # Cells were stripped on read, so no further normalization is needed here.
    return _encode_columns(_load_categorical_rows(filepath, skip_header, delimiter, encoding))


def _load_categorical_rows(filepath: str | Path,
                           skip_header: bool = True,
                           delimiter: str = ',',
                           encoding: str = 'utf-8-sig') -> np.ndarray:
    """Read a categorical file into a 2-D object array of stripped cells."""
    import csv

    filepath = Path(filepath)
    data_rows = []

    # utf-8-sig: a byte-order mark must not become part of the first cell, or
    # that value gets a code of its own and no longer matches the same value
    # elsewhere. newline='' is what the csv module requires, so that a quoted
    # cell holding a line break is read as written on every platform.
    try:
        with open(filepath, 'r', encoding=encoding, newline='') as f:
            reader = csv.reader(f, delimiter=delimiter)

            if skip_header:
                try:
                    next(reader)
                except StopIteration:
                    pass

            for row in reader:
                if row:
                    data_rows.append([cell.strip() for cell in row])
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{filepath} is not valid {encoding} text (byte {exc.start}). A CSV "
            "saved by Excel on Windows is usually cp1252: pass "
            "encoding='cp1252', or re-save the file as 'CSV UTF-8'."
        ) from exc

    if not data_rows:
        raise ValueError(f"No data found in {filepath}")

    # A short row would otherwise become a 1-D array of lists, whose cells are
    # whole rows; that failed later and far from here, or not at all.
    widths = {len(row) for row in data_rows}
    if len(widths) > 1:
        raise ValueError(
            f"Could not parse file {filepath}: its rows have different numbers "
            f"of fields ({', '.join(str(w) for w in sorted(widths))})."
        )

    return np.array(data_rows, dtype=object)


def encode_categorical_data(raw_data: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Encode raw categorical data (numpy array) to integers.
    
    Args:
        raw_data: Raw categorical data as numpy array (strings/objects)
        
    Returns:
        Tuple of (encoded_data, category_mapping)
    """
    def normalize(val):
        """Object arrays may hold None or padded strings; both mean missing."""
        val_str = str(val).strip() if val is not None else ""
        return "" if val_str == "None" else val_str

    return _encode_columns(raw_data, normalize)


def prepare_data(x: str | Path | np.ndarray, 
                 y: str | Path | np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Prepare data for distance computation by loading files if needed.
    
    Args:
        x: First input (numpy array or filepath)
        y: Second input (numpy array or filepath), optional
        
    Returns:
        Tuple of (x_array, y_array) as numpy arrays
    """
    # Load x if it's a file
    if isinstance(x, (str, Path)):
        x_array = load_data(x)
    elif isinstance(x, np.ndarray):
        x_array = x
    else:
        raise TypeError(f"x must be numpy array or file path, got {type(x)}")
    
    # Load y if provided and if it's a file
    if y is None:
        y_array = None
    elif isinstance(y, (str, Path)):
        y_array = load_data(y)
    elif isinstance(y, np.ndarray):
        y_array = y
    else:
        raise TypeError(f"y must be numpy array, file path, or None, got {type(y)}")
    
    return x_array, y_array


def prepare_categorical_data(x: str | Path | np.ndarray, 
                            y: str | Path | np.ndarray | None = None,
                            **kwargs) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Prepare categorical data for distance computation.
    
    Loads and encodes categorical files, or encodes pre-loaded arrays. When
    both x and y are raw (files or string arrays), they are encoded under one
    shared vocabulary, so the same value receives the same code on both sides
    --- which is what makes the codes comparable. Mixing an already-encoded
    array with raw data raises, because codes assigned here could not be
    consistent with the existing ones.

    Args:
        x: First input (pre-loaded array or filepath to categorical data)
        y: Second input (optional)
        **kwargs: Arguments for load_categorical_data (skip_header, delimiter, encoding)

    Returns:
        Tuple of (x_encoded, y_encoded) as integer arrays

    Examples:
        >>> # Load raw categorical files; one vocabulary spans both
        >>> x, y = prepare_categorical_data('data1.csv', 'data2.csv')

        >>> # Use pre-loaded arrays (strings will be encoded)
        >>> raw_data = np.array([["Red", "Large"], ["Blue", "Small"]])
        >>> x, y = prepare_categorical_data(raw_data, np.array([["Red", "Small"]]))

        >>> # Single dataset for pairwise
        >>> x, _ = prepare_categorical_data('categories.txt')
    """
    x_encoded, y_encoded, _, _ = prepare_categorical_data_with_mappings(x, y, **kwargs)
    return x_encoded, y_encoded


def prepare_categorical_data_with_mappings(x: str | Path | np.ndarray, 
                                          y: str | Path | np.ndarray | None = None,
                                          **kwargs) -> tuple[np.ndarray, np.ndarray | None, dict | None, dict | None]:
    """
    Prepare categorical data for distance computation, returning both encoded data and mappings.

    Args:
        x: First input (pre-loaded array or filepath to categorical data)
        y: Second input (optional)
        **kwargs: Arguments for load_categorical_data (skip_header, delimiter, encoding)

    Returns:
        Tuple of (x_encoded, y_encoded, x_mappings, y_mappings). When both
        inputs were raw, x_mappings and y_mappings are the same shared
        mapping; for already-encoded input they are None.
    """
    # Only y may be omitted. The classifier returns None for a None input,
    # which is what the declared return type admits for y and rejected for x.
    x_pair = _categorical_form(x, "x")
    if x_pair is None:
        raise TypeError(
            "x must be numpy array or file path, got None. Only y may be "
            "omitted, for pairwise use."
        )
    x_form, x_val = x_pair
    y_pair = _categorical_form(y, "y")

    if y_pair is None:
        # Single input: encode it alone, exactly as before.
        # The form and the payload type are set together by _categorical_form
        # - "file" carries the path, the other two carry the array - but that
        # correlation is not something the tuple's annotation can state, so
        # each branch names the type its own form guarantees.
        if x_form == "encoded":
            return cast(np.ndarray, x_val), None, None, None
        if x_form == "file":
            x_encoded, x_mappings = load_categorical_data(cast("str | Path", x_val), **kwargs)
        else:
            x_encoded, x_mappings = encode_categorical_data(cast(np.ndarray, x_val))
        return x_encoded, None, x_mappings, None

    y_form, y_val = y_pair
    if (x_form == "encoded") != (y_form == "encoded"):
        raise TypeError(
            "x and y mix already-encoded integer codes with raw categorical "
            "values. Codes assigned here could not be consistent with the "
            "existing ones, so the two sides would not be comparable; encode "
            "both the same way instead."
        )

    if x_form == "encoded":
        # Both pre-encoded: the caller owns the coding and its consistency.
        return cast(np.ndarray, x_val), cast(np.ndarray, y_val), None, None

    # Both raw: one vocabulary across the two inputs, so the same value gets
    # the same code whichever side it appears on. Encoding each side alone
    # assigned codes by order of first appearance within that side, which made
    # identical records compare as total mismatches when their categories
    # arrived in different orders.
    x_rows = _categorical_rows(x_form, x_val, **kwargs)
    y_rows = _categorical_rows(y_form, y_val, **kwargs)
    if x_rows.shape[1] != y_rows.shape[1]:
        raise ValueError(
            f"x has {x_rows.shape[1]} attributes but y has {y_rows.shape[1]}; "
            "categorical inputs must compare the same attributes."
        )

    encoded, mapping = _encode_columns(np.concatenate([x_rows, y_rows], axis=0))
    x_encoded = encoded[:len(x_rows)]
    y_encoded = encoded[len(x_rows):]
    # A 1-D raw array was one record, so hand its row back as 1-D.
    if isinstance(x_val, np.ndarray) and x_val.ndim == 1:
        x_encoded = x_encoded.reshape(-1)
    if isinstance(y_val, np.ndarray) and y_val.ndim == 1:
        y_encoded = y_encoded.reshape(-1)
    return x_encoded, y_encoded, mapping, mapping


def load_distribution_data(filepath: str | Path,
                           normalize: bool = True,
                           epsilon: float = 0.0) -> np.ndarray:
    """
    Load distribution data from file and optionally normalize.
    
    Supports same formats as load_data() but with distribution-specific processing.
    
    Args:
        filepath: Path to data file (CSV, NPY, TXT)
        normalize: Whether to normalize to probability distributions (default: True)
        epsilon: Smoothing parameter to add before normalization (default: 0.0)
        
    Returns:
        Normalized distribution(s) as numpy array
        
    Examples:
        >>> # Load and auto-normalize counts to probabilities
        >>> dist = load_distribution_data('word_counts.csv', normalize=True)
        
        >>> # Load pre-normalized distributions
        >>> dist = load_distribution_data('probabilities.npy', normalize=False)
        
        >>> # Load with smoothing
        >>> dist = load_distribution_data('counts.txt', normalize=True, epsilon=1e-10)
    """
    # Reuse existing load_data function
    data = load_data(filepath)
    
    if normalize:
        from .utils.distribution_utils import normalize_distribution
        # Normalize each row (assuming rows are distributions)
        if data.ndim == 1:
            data = normalize_distribution(data, epsilon=epsilon)
        else:
            data = normalize_distribution(data, axis=1, epsilon=epsilon)
    
    return data


def normalize_distribution(arr: np.ndarray | list, 
                          axis: int | None = None,
                          epsilon: float = 0.0) -> np.ndarray:
    """
    Normalize array to probability distribution(s).
    
    Converts raw counts or unnormalized values to probabilities that sum to 1.
    This is a convenience wrapper around distribution_utils.normalize_distribution.
    
    Args:
        arr: Input array (counts or unnormalized probabilities)
        axis: Axis along which to normalize
              - None: Normalize 1D array or auto-detect for 2D (default: row-wise)
              - 0: Normalize columns (each column sums to 1)
              - 1: Normalize rows (each row sums to 1)
        epsilon: Small value to add before normalization for smoothing (default: 0.0)
        
    Returns:
        Normalized probability distribution(s)
        
    Raises:
        ValueError: If array contains negative values
        
    Examples:
        >>> # Normalize word counts to probabilities
        >>> counts = [50, 30, 20]
        >>> probs = normalize_distribution(counts)
        >>> print(probs)
        [0.5 0.3 0.2]
        
        >>> # Normalize multiple distributions (row-wise)
        >>> counts = [[10, 20, 30], [15, 15, 0]]
        >>> probs = normalize_distribution(counts)
        >>> print(probs)
        [[0.16666667 0.33333333 0.5       ]
         [0.5        0.5        0.        ]]
        
        >>> # With smoothing to avoid zeros
        >>> counts = [100, 0, 0]
        >>> probs = normalize_distribution(counts, epsilon=1e-10)
        >>> print(probs)  # No exact zeros
        [1.00000000e+00 1.00000000e-12 1.00000000e-12]
        
        >>> # Column-wise normalization
        >>> data = [[1, 2], [3, 4]]
        >>> probs = normalize_distribution(data, axis=0)
        >>> print(probs)
        [[0.25 0.33333333]
         [0.75 0.66666667]]
    """
    from .utils.distribution_utils import normalize_distribution as _normalize
    return _normalize(arr, axis=axis, epsilon=epsilon)


def validate_distribution(arr: np.ndarray | list,
                         tolerance: float = 1e-6) -> bool:
    """
    Validate that array represents valid probability distribution(s).
    
    Checks:
    1. All values are non-negative
    2. Each distribution sums to 1 (within tolerance)
    
    Args:
        arr: Array to validate
        tolerance: Tolerance for sum-to-one check (default: 1e-6)
        
    Returns:
        True if valid, False otherwise (does not raise errors)
        
    Examples:
        >>> validate_distribution([0.5, 0.3, 0.2])
        True
        
        >>> validate_distribution([0.5, 0.6])  # Doesn't sum to 1
        False
        
        >>> validate_distribution([-0.1, 1.1])  # Has negative value
        False
        
        >>> # Multiple distributions
        >>> validate_distribution([[0.5, 0.5], [0.4, 0.6]])
        True
    """
    from .utils.distribution_utils import is_valid_distribution
    arr = np.asarray(arr)
    return is_valid_distribution(arr, tolerance=tolerance)


def prepare_distribution_data(x: str | Path | np.ndarray | list,
                             y: str | Path | np.ndarray | list | None = None,
                             normalize: bool = False,
                             epsilon: float = 0.0,
                             validate: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Prepare distribution data for KL divergence and other distribution metrics.
    
    Handles loading from files, normalization, and validation in one step.
    
    Args:
        x: First distribution(s) - filepath, array, or list
        y: Second distribution(s) - optional, filepath, array, or list
        normalize: Whether to normalize inputs to sum to 1 (default: False)
        epsilon: Smoothing parameter for normalization (default: 0.0)
        validate: Whether to validate distributions sum to 1 (default: True)
        
    Returns:
        Tuple of (x_array, y_array) as numpy arrays
        
    Raises:
        ValueError: If validate=True and distributions are invalid
        
    Examples:
        >>> # Load and prepare pre-normalized distributions
        >>> p, q = prepare_distribution_data('dist1.csv', 'dist2.csv')
        
        >>> # Auto-normalize raw counts
        >>> counts1 = [50, 30, 20]
        >>> counts2 = [40, 40, 20]
        >>> p, q = prepare_distribution_data(counts1, counts2, normalize=True)
        
        >>> # Single distribution for pairwise comparison
        >>> dists, _ = prepare_distribution_data('multiple_dists.npy')
        
        >>> # With smoothing
        >>> p, q = prepare_distribution_data(
        ...     [100, 0, 0], 
        ...     [50, 50, 0], 
        ...     normalize=True, 
        ...     epsilon=1e-10
        ... )
    """
    from .utils.distribution_utils import validate_distribution as _validate

    # Only y may be omitted. Written as a check rather than an assert, which
    # python -O would strip.
    x_array = _resolve_distribution(x, "x", normalize, epsilon)
    if x_array is None:
        raise TypeError(
            "x must be numpy array, list or file path, got None. Only y may "
            "be omitted, for pairwise use."
        )
    if validate:
        _validate(x_array, name="x (first distribution)")

    y_array = _resolve_distribution(y, "y", normalize, epsilon)
    if y_array is not None and validate:
        _validate(y_array, name="y (second distribution)")

    return x_array, y_array


def add_smoothing(arr: np.ndarray | list,
                 epsilon: float = 1e-10,
                 method: str = 'additive') -> np.ndarray:
    """
    Add smoothing to distribution to avoid zero probabilities.
    
    Useful when computing KL divergence to avoid infinite values.
    
    Args:
        arr: Input distribution (should be normalized or will be normalized)
        epsilon: Smoothing parameter (default: 1e-10)
        method: Smoothing method - 'additive' or 'laplace' (default: 'additive')
            - 'additive': Add epsilon to all values, then renormalize
            - 'laplace': Same as additive (Laplace smoothing)
        
    Returns:
        Smoothed probability distribution
        
    Examples:
        >>> # Add smoothing to avoid zeros
        >>> dist = [0.5, 0.5, 0.0]
        >>> smoothed = add_smoothing(dist, epsilon=1e-10)
        >>> print(smoothed)
        [0.5 0.5 1e-10]  # (approximately, after renormalization)
        
        >>> # Laplace smoothing
        >>> dist = [1.0, 0.0]
        >>> smoothed = add_smoothing(dist, epsilon=0.1, method='laplace')
        >>> print(smoothed)
        [0.91666667 0.08333333]
    """
    from .utils.distribution_utils import add_smoothing as _add_smoothing
    return _add_smoothing(arr, epsilon=epsilon, method=method)