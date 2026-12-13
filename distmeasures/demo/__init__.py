# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Runnable demonstrations for every registered metric.

Each metric gets a demo showing its formula, the sample data it is applied to,
its result in every computation mode it supports, and a one-line reading of that
result. :func:`demo` presents a menu over all of them.

The demos are generated from one renderer rather than written out per metric:
the sample data follows from the metric's family, the formula is quoted from the
metric's own docstring, and the interpretation comes from a small table. That
keeps 91 demos consistent with each other and with the library, instead of
drifting the way 91 hand-written scripts would.

Entry points:
    demo()                  interactive menu
    demo("jaccard")         run one metric's demo directly
    run_demo("jaccard")     same, without menu handling
    available_demos()       metric names grouped by family
    python -m distmeasures.demo   the menu, from a shell (see __main__.py)
"""

import importlib
import inspect
import sys
import warnings
from typing import Any

import numpy as np

from ..registry import DISTANCE_REGISTRY

__all__ = ["demo", "run_demo", "available_demos", "DemoError"]


class DemoError(Exception):
    """Raised when a demo is requested for an unknown metric."""


# ---------------------------------------------------------------------------
# Sample data, one set per family
# ---------------------------------------------------------------------------

def _sample_data():
    """
    Build the sample datasets the demos run on.

    Fixed seed so that demo output is reproducible and can be asserted on.

    Returns:
        Dict mapping family name to a (x, y) pair of arrays
    """
    rng = np.random.default_rng(20240101)

    def _distribution(shape):
        """Legible and exactly normalised.

        Rounding then dividing reintroduces long decimals, so the last column
        absorbs the rounding error instead: every other entry stays short and
        each row still sums to exactly 1.
        """
        values = np.round(rng.random(shape), 3)
        values /= values.sum(axis=1, keepdims=True)
        values = np.round(values, 3)
        values[:, -1] = 1.0 - values[:, :-1].sum(axis=1)
        return values

    def _learned():
        """Two separated groups of 15 samples, each holding five of every class.

        The local metric splits its training data into regions and fits each
        one on its own. On structureless data the split was arbitrary and left
        one region with a single sample of a class, so the demo warned about
        its own data. Offset groups give a split that no seed, library version
        or platform can move, and balanced labels put every class in each one.
        """
        features = np.round(rng.normal(size=(30, 4)), 3)
        features[15:] += 5.0
        return features, np.tile(np.arange(3), 10)

    probabilities = _distribution((4, 5))
    other_probabilities = _distribution((4, 5))

    return {
        "numeric": (np.round(rng.random((4, 5)) + 0.5, 3),
                    np.round(rng.random((4, 5)) + 0.5, 3)),
        "angular": (np.round(rng.random((4, 5)) + 0.5, 3),
                    np.round(rng.random((4, 5)) + 0.5, 3)),
        "binary": (rng.integers(0, 2, (4, 6)), rng.integers(0, 2, (4, 6))),
        "categorical": (rng.integers(0, 3, (4, 5)), rng.integers(0, 3, (4, 5))),
        "distribution": (probabilities, other_probabilities),
        "information": (rng.integers(0, 3, 120), rng.integers(0, 3, 120)),
        "structure": ("kitten", "sitting"),
        "timeseries": ([0.0, 1.0, 2.0, 1.0, 0.0], [0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 0.0]),
        # One length, so that the Hamming distance is defined too.
        "text": ("john smith", "joan smyth"),
        "sample": ([1.2, 0.4, 2.1, 1.7, 0.9], [2.3, 3.1, 2.8, 1.9]),
        # (latitude, longitude): Paris, London, Rabat, New York; Tokyo, Sydney,
        # Cairo, Sao Paulo.
        "geographic": (np.array([[48.8566, 2.3522], [51.5074, -0.1278],
                                 [34.0209, -6.8416], [40.7128, -74.0060]]),
                       np.array([[35.6762, 139.6503], [-33.8688, 151.2093],
                                 [30.0444, 31.2357], [-23.5505, -46.6333]])),
        # Records of age, occupation, education level (ranked 0 to 2) and
        # whether the person owns a car.
        "mixed": (np.array([[34, "teacher", 1, 1], [52, "engineer", 2, 1],
                            [23, "student", 0, 0], [41, "nurse", 1, 0]], dtype=object),
                  np.array([[29, "engineer", 2, 0], [61, "teacher", 1, 1],
                            [45, "nurse", 1, 1], [19, "student", 0, 0]], dtype=object)),
        # Drawn last, so changing it moves no other family's sample.
        "learned": _learned(),
    }


SAMPLES = _sample_data()

#: Families whose items are compared whole (sequences, series): their demos
#: show point-to-point and the pairwise matrix of this collection.
COLLECTIONS = {
    "structure": ["kitten", "sitting", "mitten"],
    "timeseries": [[0.0, 1.0, 2.0, 1.0, 0.0], [0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 0.0],
                   [2.0, 1.0, 0.0, 1.0, 2.0]],
    "text": ["john smith", "joan smyth", "mary smith"],
    "sample": [[1.2, 0.4, 2.1, 1.7, 0.9], [2.3, 3.1, 2.8, 1.9], [1.0, 1.5, 0.6]],
}

MIXED_TYPES = ["numeric", "categorical", "ordinal", "binary"]

#: Extra keyword arguments for metrics that cannot run on defaults alone.
EXTRA_KWARGS = {
    "minkowski": {"p": 3},
    "seuclidean": {"V": np.var(SAMPLES["numeric"][0], axis=0, ddof=1)},
    "l1_log": {"epsilon": 1e-8},
    "lcss": {"epsilon": 0.5},
    # The kinds of the mixed sample's features, and the ranges of the numeric
    # ones over both arrays, so that every mode scales by the same ones.
    "gower": {"feature_types": MIXED_TYPES, "ranges": [42.0, np.nan, 2.0, np.nan]},
    "heom": {"feature_types": MIXED_TYPES, "ranges": [42.0, np.nan, 2.0, np.nan]},
}

#: Metrics whose inputs are not two arrays of the same family shape. Each entry
#: is a callable returning (description, thunk) so the renderer can still show
#: something meaningful without pretending the standard modes apply.
SPECIAL = {"graph_edit", "tree_edit", "kernel", "lmnn", "nca", "rca", "local", "hvdm"}

#: One-line readings of a metric's output, keyed by family. Individual metrics
#: override this where their range or direction differs.
FAMILY_READING = {
    "numeric": "larger means further apart",
    "angular": "compares orientation rather than magnitude",
    "binary": "computed from the 2x2 co-occurrence table of the two vectors",
    "categorical": "built from how often each category value occurs",
    "distribution": "compares two probability distributions",
    "information": "in nats (natural logarithm) by default; base='2' gives bits",
    "structure": "counts the edits needed to turn one sequence into the other",
    "timeseries": "aligns the two series in time before comparing them; lengths may differ",
    "text": "1.0 for identical strings; tolerant of typing errors and reordered words",
    "sample": "0.0 when the two samples come from the same distribution; sizes may differ",
    "geographic": "kilometres along the Earth's surface between (latitude, longitude) points",
    "mixed": "compares numbers, ranks, categories and flags each in its own way",
    "learned": "uses a metric fitted to labelled training data",
}

METRIC_READING = {
    "jaccard": "share of attributes present in either vector that are present in both",
    "dice": "like Jaccard but weights shared presences twice as heavily",
    "cosine": "1.0 means identical orientation, 0.0 means orthogonal",
    "euclidean": "straight-line distance; 0.0 means identical points",
    "manhattan": "sum of per-axis distances, so it moves along the grid",
    "chebyshev": "the single largest per-axis difference",
    "hamming": "how many positions differ",
    "kullback_leibler": "asymmetric: D(P||Q) is not D(Q||P)",
    "jensen_shannon": "symmetric and bounded, unlike KL divergence",
    "mutual_information": "0.0 means the two labellings are independent",
    "ncd": "a ratio of compressed sizes: near 0 for similar inputs, near 1 for unrelated ones",
    "edit_distance": "number of single-character insertions, deletions or substitutions",
    # The sample data contains an all-zero row on purpose, and Cole is the one
    # measure here that is undefined against it. Saying so is the difference
    # between showing an edge case and appearing to be broken.
    "cole": ("NaN where a vector is constant: a marginal total is zero, so "
             "association is undefined there, as it is for a correlation "
             "against a vector with no variance"),
    "mahalanobis": ("scales by the covariance, so it needs more samples than "
                    "features; with fewer it falls back to a pseudo-inverse "
                    "and says so"),
}


# ---------------------------------------------------------------------------
# Formula extraction
# ---------------------------------------------------------------------------

def _formula_for(name):
    """
    Quote the metric's formula from its own docstring.

    Only an explicit ``Formula:`` line counts. Guessing which docstring line is
    the definition proved unsafe - a pattern loose enough to catch every metric
    also matched variable glossaries such as "a = both vectors have 1", and a
    demo that prints a wrong formula is worse than one that prints none. Metrics
    whose definition is an algorithm rather than a closed form simply have no
    such line, and the demo omits it.

    Args:
        name: Registered metric name

    Returns:
        Formula string, or None when the docstring does not declare one
    """
    module_path, class_name = DISTANCE_REGISTRY[name]
    obj = getattr(importlib.import_module(module_path), class_name)
    doc = "\n".join(filter(None, [inspect.getdoc(obj),
                                  inspect.getdoc(getattr(obj, "compute", None))]))

    for raw in doc.splitlines():
        line = raw.strip()
        if line.startswith("Formula:"):
            return line[len("Formula:"):].strip()
    return None


# ---------------------------------------------------------------------------
# Console safety
# ---------------------------------------------------------------------------

#: ASCII stand-ins for the mathematical notation the formulas use. Applied only
#: when the destination stream cannot encode the text as written.
_ASCII_NOTATION = {
    "\u2211": "sum", "\u03a3": "sum",      # ∑ Σ
    "\u03b5": "eps",                        # ε
    "\u03c7": "chi",                        # χ
    "\u2229": "n", "\u222a": "u",          # ∩ ∪
    "\u0233": "y_bar",                      # ȳ
    "\u0304": "_bar",                       # combining macron, as in x̄
    "\u00b2": "^2", "\u00b3": "^3",        # ² ³
    "\u221a": "sqrt", "\u2264": "<=", "\u2265": ">=", "\u2260": "!=",
    "\u2248": "~", "\u00d7": "x", "\u00b7": "*", "\u2212": "-",
    "\u221e": "inf", "\u2208": "in", "\u2192": "->", "\u2194": "<->",
    "\u2113": "l",                         # ℓ, prefix length in Jaro-Winkler
}


class _ConsoleSafe:
    """
    Write-through wrapper that keeps demo output printable on any console.

    The formulas are quoted from the docstrings and use real mathematical
    notation - ∑, ∩, χ² - which a UTF-8 terminal shows as written. A Windows
    console in a legacy code page (cp1252, cp850) cannot encode those, and a
    plain ``print`` there raises UnicodeEncodeError, which once took 28 of
    the demos down. Each write is tried as-is against the stream's own encoding
    and error policy; only text the stream would refuse is rewritten in
    ASCII, so nothing changes where the notation displays correctly.
    """

    def __init__(self, stream):
        self._stream = stream
        self._encoding = getattr(stream, "encoding", None)
        self._errors = getattr(stream, "errors", None) or "strict"

    def write(self, text: str) -> int:
        if self._stream is None:
            # pythonw.exe and some GUI hosts have no console: sys.stdout is
            # None, and a plain print() is a silent no-op there. Match that.
            return len(text)
        if self._encoding:
            try:
                text.encode(self._encoding, self._errors)
            except UnicodeEncodeError:
                text = "".join(_ASCII_NOTATION.get(c, c) for c in text)
                # Anything still unencodable is unforeseen notation; degrade it
                # rather than let a demo crash over a glyph.
                text = (text.encode(self._encoding, "replace")
                            .decode(self._encoding, "replace"))
        return self._stream.write(text)

    def flush(self):
        flush = getattr(self._stream, "flush", None)
        if flush is not None:
            flush()

    def __getattr__(self, attr):
        return getattr(self._stream, attr)


def _console_safe(out):
    """Wrap ``out`` once; an already wrapped stream is returned as it is."""
    return out if isinstance(out, _ConsoleSafe) else _ConsoleSafe(out)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _family_of(name):
    """Return the package sub-family a metric is registered under."""
    return DISTANCE_REGISTRY[name][0].split(".")[1]


def _format_result(value):
    """
    Render a metric result compactly enough for a terminal.

    Args:
        value: Scalar or array returned by a metric

    Returns:
        Printable string
    """
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return f"{float(array):.6f}"
    with np.printoptions(precision=4, suppress=True, threshold=40, linewidth=68):
        text = str(array)
    return text.replace("\n", "\n" + " " * 19)


def _modes_for(name, x, y):
    """
    Build the list of (label, arguments) pairs a metric should be shown in.

    Args:
        name: Registered metric name
        x: First sample input
        y: Second sample input

    Returns:
        List of (label, args, kwargs) tuples
    """
    if _family_of(name) in COLLECTIONS:
        return [("point-to-point", (x, y), {}),
                ("pairwise", (COLLECTIONS[_family_of(name)],), {})]
    if name == "ncd":
        return [("point-to-point", (x, y), {})]
    if _family_of(name) == "information":
        # Each row is one variable, so the pairwise matrix of the two
        # labellings stacked as rows compares them, as in every other family.
        return [("point-to-point", (x, y), {}),
                ("pairwise (rows)", (np.vstack([x, y]),), {})]
    # seuclidean is given a variance vector in EXTRA_KWARGS, and its length has
    # to match the features being compared. Under axis=1 the columns become the
    # points, so the feature count is x.shape[0], not x.shape[1].
    # Annotated: the literal alone types the dict as dict[str, int], and
    # the V below is an array.
    axis1_extra: dict[str, Any] = {"axis": 1}
    if name == "seuclidean":
        axis1_extra["V"] = np.var(np.asarray(x), axis=1, ddof=1)
    # A point is two coordinates and a record a row of mixed values, so with
    # axis=1 the points are the columns of the transposed sample.
    columns = (x.T, y.T) if _family_of(name) in {"geographic", "mixed"} else (x, y)

    return [
        ("point-to-point", (x[0], y[0]), {}),
        ("point-to-array", (x[0], y), {}),
        ("array-to-array", (x, y), {}),
        ("pairwise", (x,), {}),
        ("axis=1 (columns)", columns, axis1_extra),
    ]


def _describe_input(name, x, y):
    """Render the sample inputs for the header block."""
    if _family_of(name) in COLLECTIONS:
        return [f"x = {x!r}", f"y = {y!r}"]
    if _family_of(name) == "information":
        return [f"x = {np.asarray(x)[:12]} ...  ({len(x)} labels)",
                f"y = {np.asarray(y)[:12]} ...  ({len(y)} labels)"]
    return [f"x[0] = {np.asarray(x)[0]}", f"y[0] = {np.asarray(y)[0]}",
            f"x, y have shape {np.shape(x)}"]


def _load_class(name):
    module_path, class_name = DISTANCE_REGISTRY[name]
    return getattr(importlib.import_module(module_path), class_name)


def _run_special(name, out):
    """
    Demo the metrics that do not take two plain arrays.

    The learned metrics must be fitted first, and the two graph/tree measures
    take structured inputs, so these are shown on their own terms rather than
    forced through the standard modes.

    Args:
        name: Registered metric name
        out: Stream to write to
    """
    from .. import get_distance

    if name in {"lmnn", "nca", "rca", "kernel", "local"}:
        X, y = SAMPLES["learned"]
        cls = _load_class(name)
        kwargs = {"k": 3} if name == "lmnn" else {}
        if name == "local":
            kwargs = {"n_regions": 2, "random_state": 0}
        model = cls(**kwargs).fit(X, y)
        print(f"  fitted on {X.shape[0]} labelled samples of {X.shape[1]} features", file=out)
        print(f"  {'point-to-point':<17}{_format_result(model.compute(X[0], X[1]))}", file=out)
        print(f"  {'point-to-array':<17}{_format_result(model.compute(X[0], X[:4]))}", file=out)
        print("  axis=1 (columns) rejected: a fitted metric is tied to its "
              "training feature space", file=out)
        return

    if name == "hvdm":
        x, y = SAMPLES["mixed"]
        records = np.vstack([x, y])
        labels = [1, 1, 0, 0, 0, 1, 1, 0]
        model = _load_class(name)().fit(records, labels, feature_types=MIXED_TYPES)
        print(f"  fitted on {len(records)} labelled records of {records.shape[1]} features "
              "(age, occupation, education, car)", file=out)
        print(f"  {'point-to-point':<17}{_format_result(model.compute(x[0], y[0]))}", file=out)
        print(f"  {'point-to-array':<17}{_format_result(model.compute(x[0], y))}", file=out)
        print(f"  {'pairwise':<17}{_format_result(model.compute(x))}", file=out)
        return

    if name == "tree_edit":
        tree_a = {"label": "a", "children": [{"label": "b", "children": []}]}
        tree_b = {"label": "a", "children": [{"label": "c", "children": []}]}
        print(f"  tree A = {tree_a}", file=out)
        print(f"  tree B = {tree_b}", file=out)
        print(f"  {'distance':<17}{_format_result(get_distance(name, tree_a, tree_b))}", file=out)
        return

    graph_a = {"n1": ["n2"], "n2": ["n1"]}
    graph_b = {"n1": ["n2"], "n2": ["n1", "n3"], "n3": ["n2"]}
    print(f"  graph A = {graph_a}", file=out)
    print(f"  graph B = {graph_b}", file=out)
    print(f"  {'distance':<17}{_format_result(get_distance(name, graph_a, graph_b))}", file=out)


def _run_standard_modes(name, family, out):
    """
    Show a metric across every computation mode its family supports.

    Args:
        name: Registered metric name
        family: The metric's package sub-family
        out: Stream to write to
    """
    from .. import get_distance

    x, y = SAMPLES[family]
    for line in _describe_input(name, x, y):
        print(f"  {line}", file=out)
    print("", file=out)

    kwargs = EXTRA_KWARGS.get(name, {})
    for label, args, extra in _modes_for(name, x, y):
        call = dict(kwargs)
        call.update(extra)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = get_distance(name, *args, **call)
        except Exception as exc:                # noqa: BLE001 - demo must not abort
            # Report why, not just that: a metric refusing a mode is usually
            # stating a real constraint, which is worth showing.
            reason = " ".join(str(exc).split())
            if len(reason) > 74:
                reason = reason[:71] + "..."
            print(f"  {label:<17}n/a - {reason}", file=out)
        else:
            print(f"  {label:<17}{_format_result(result)}", file=out)


def run_demo(name, out=None):
    """
    Run one metric's demonstration.

    Args:
        name: Registered metric name
        out: Stream to write to (defaults to stdout)

    Raises:
        DemoError: If the metric is not registered
    """
    if name not in DISTANCE_REGISTRY:
        raise DemoError(f"Unknown metric {name!r}. Use available_demos() to list them.")

    out = _console_safe(sys.stdout if out is None else out)

    family = _family_of(name)
    print(f"\n=== {name}  ({family}) ===", file=out)

    formula = _formula_for(name)
    if formula:
        print(f"  {formula}", file=out)

    print("", file=out)
    if name in SPECIAL:
        _run_special(name, out)
    else:
        _run_standard_modes(name, family, out)

    reading = METRIC_READING.get(name, FAMILY_READING[family])
    print(f"\n  -> {reading}", file=out)


def available_demos():
    """
    List every metric that has a demo, grouped by family.

    Returns:
        Dict mapping family name to a sorted list of metric names
    """
    grouped = {}
    for name in sorted(DISTANCE_REGISTRY):
        grouped.setdefault(_family_of(name), []).append(name)
    return grouped


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------

def _menu_entries():
    """Return the numbered menu as a list of (index, family, name)."""
    entries = []
    for family, names in sorted(available_demos().items()):
        for name in names:
            entries.append((len(entries) + 1, family, name))
    return entries


def _print_menu(entries, out):
    """Render the menu, grouped by family, in columns."""
    print("\n" + "=" * 66, file=out)
    print("  distmeasures demos".center(66), file=out)
    print("=" * 66, file=out)
    current = None
    for index, family, name in entries:
        if family != current:
            current = family
            print(f"\n  {family.upper()}", file=out)
        print(f"    {index:>3}. {name}", file=out)
    print("\n  Enter a number or metric name.", file=out)
    print("  'all' runs every demo, a family name runs that family, 'q' quits.", file=out)


#: Inputs that end the menu loop.
_QUIT_WORDS = {"q", "quit", "exit"}


def _resolve_choice(choice, entries):
    """
    Turn a menu entry typed by the user into the metrics to run.

    Args:
        choice: Raw input, already stripped
        entries: Menu rows as (index, family, name)

    Returns:
        List of metric names to run - empty to simply redisplay the menu - or
        None if the input matched nothing, which the caller reports.
    """
    if not choice:
        return []

    lowered = choice.lower()
    if lowered == "all":
        return [name for _, _, name in entries]

    families = available_demos()
    if lowered in families:
        return families[lowered]

    by_number = {str(index): name for index, _, name in entries}
    metric = by_number.get(choice, choice)
    return [metric] if metric in DISTANCE_REGISTRY else None


def demo(name=None, out=None, input_fn=input):
    """
    Show the demo menu, or run one metric's demo directly.

    Args:
        name: Metric to run. When omitted, an interactive menu is shown.
        out: Stream to write to (defaults to stdout)
        input_fn: Callable used to read the user's choice. Injectable so the
            menu can be driven in tests without a terminal.

    Raises:
        DemoError: If an explicitly requested metric is not registered
    """
    out = _console_safe(sys.stdout if out is None else out)

    if name is not None:
        run_demo(name, out=out)
        return

    entries = _menu_entries()

    while True:
        _print_menu(entries, out)
        try:
            choice = input_fn("\n  choice> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  bye.", file=out)
            return

        if choice.lower() in _QUIT_WORDS:
            print("  bye.", file=out)
            return

        selected = _resolve_choice(choice, entries)
        if selected is None:
            print(f"  no such metric or option: {choice!r}", file=out)
            continue
        for metric in selected:
            run_demo(metric, out=out)
