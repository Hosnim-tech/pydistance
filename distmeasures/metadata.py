# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""What each measure is: its family, whether it is a distance or a similarity,
its range and its properties.

With measures that mix distances and similarities, a caller needs to know which
way is "more alike" before ranking anything; nearest(), the scikit-learn
adapter and compare_metrics() all read it from here. The facts live in one
table per family, in distmeasures/_info/, so that a family is described next
to nothing but itself.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
import importlib
import math
from typing import Any

import numpy as np

#: Families, in the order the manual presents them. Each has a table module
#: distmeasures._info.<family> defining INFO, a dict from name to fields.
FAMILIES = ("numeric", "angular", "binary", "categorical", "mixed", "distribution",
            "sample", "information", "structure", "text", "timeseries",
            "geographic", "learned")

KINDS = ("distance", "similarity")

#: How a similarity is turned into a distance by to_distance().
CONVERSIONS = {
    "1-s": "d = 1 - s, for a similarity whose maximum is 1",
    "(1-s)/2": "d = (1 - s) / 2, for a similarity in [-1, 1]",
    "max-s": "d = max - s, for a similarity bounded above by max",
}


@dataclass(frozen=True)
class MetricInfo:
    """Facts about one measure.

    Attributes:
        name: Registered name, as get_distance() takes it.
        family: One of FAMILIES.
        kind: "distance" (0 means identical, larger means less alike) or
            "similarity" (larger means more alike).
        range: (low, high) of the values the measure can return for valid
            input; math.inf where it is unbounded.
        symmetric: Whether d(x, y) == d(y, x) for all inputs.
        metric: Whether the measure satisfies the metric axioms (identity,
            symmetry, triangle inequality). Always False for a similarity.
        input: What one item is: "vectors", "binary vectors",
            "category codes", "mixed rows", "probability vectors",
            "samples", "variables", "sequences", "strings", "trees",
            "graphs", "objects", "time series" or "coordinates".
        requires: Parameters that must be given for the measure to run at
            all (p for Minkowski, a fitted model for the learned metrics).
        statistics: Parameters holding dataset statistics. Left out, they are
            estimated from the data passed, which differs between calls; pass
            them, or use dataset_statistics(), for results that agree.
        identity: The value for two identical items, where it is fixed.
        conversion: Key of CONVERSIONS used by to_distance() for a
            similarity, or None when no conversion is defined.
        reference: The source of the definition.
        function: The public convenience function documented in the manual.
    """

    name: str
    family: str
    kind: str
    range: tuple[float, float]
    symmetric: bool
    metric: bool
    input: str
    reference: str
    function: str
    requires: tuple[str, ...] = ()
    statistics: tuple[str, ...] = ()
    identity: float | None = None
    conversion: str | None = None
    notes: str = field(default="", compare=False)

    def as_dict(self) -> dict[str, Any]:
        """The fields as a plain dict."""
        return asdict(self)

    @property
    def higher_is_closer(self) -> bool:
        """True for a similarity: a larger value means more alike."""
        return self.kind == "similarity"


_TABLE: dict[str, MetricInfo] = {}


def _table() -> dict[str, MetricInfo]:
    """Load every family's table on first use and check it."""
    if not _TABLE:
        for family in FAMILIES:
            module = importlib.import_module(f"distmeasures._info.{family}")
            for name, fields in module.INFO.items():
                _TABLE[name] = _check(MetricInfo(name=name, family=family, **fields))
    return _TABLE


def _check(info: MetricInfo) -> MetricInfo:
    """Reject an entry that contradicts itself, so a table error fails loudly."""
    low, high = info.range
    problems = []
    if info.kind not in KINDS:
        problems.append(f"kind {info.kind!r} is not one of {KINDS}")
    if not low <= high:
        problems.append(f"range {info.range} is empty")
    if info.kind == "similarity" and info.metric:
        problems.append("a similarity cannot be a metric")
    if info.metric and not info.symmetric:
        problems.append("a metric is symmetric")
    if info.conversion is not None and info.conversion not in CONVERSIONS:
        problems.append(f"conversion {info.conversion!r} is not one of {sorted(CONVERSIONS)}")
    if info.kind == "distance" and info.conversion is not None:
        problems.append("a distance needs no conversion")
    if info.conversion in {"1-s", "(1-s)/2"} and high != 1:
        problems.append(f"conversion {info.conversion} needs a maximum of 1, not {high}")
    if info.conversion == "max-s" and not math.isfinite(high):
        problems.append("conversion max-s needs a finite maximum")
    if problems:
        raise ValueError(f"metadata for {info.name!r}: " + "; ".join(problems))
    return info


def get_metric_info(name: str) -> MetricInfo:
    """Facts about a measure: family, kind, range, properties, requirements.

    Args:
        name: A registered name. Case, dashes and spaces are forgiven, as in
            get_distance().

    Returns:
        A MetricInfo. Its as_dict() gives the fields as a dict.

    Raises:
        ValueError: For an unknown name, with the closest registered names.

    Examples:
        >>> get_metric_info("cole").kind
        'similarity'
    """
    from .registry import DISTANCE_REGISTRY, _resolve_name
    table = _table()
    if name not in table:
        name = name if name in DISTANCE_REGISTRY else _resolve_name(name)
    if name not in table:
        # Registered by a user with register_distance(), so not described here.
        raise ValueError(f"No metadata for {name!r}: it was registered at run time "
                         "and is not one of the measures shipped with the package.")
    return table[name]


def find_metrics(family: str | Iterable[str] | None = None,
                 kind: str | None = None,
                 metric: bool | None = None,
                 symmetric: bool | None = None,
                 input: str | None = None) -> list[str]:
    """Names of the measures with the given properties, in manual order.

    Every argument left as None matches everything.

    Args:
        family: A family name, or several.
        kind: "distance" or "similarity".
        metric: True for true metrics only, False for the others.
        symmetric: True for symmetric measures only, False for the others.
        input: The kind of item compared, as in MetricInfo.input.

    Returns:
        A list of registered names.

    Raises:
        ValueError: For a family or kind that does not exist, which would
            otherwise match nothing and look like an empty answer.
    """
    families = None
    if family is not None:
        families = {family} if isinstance(family, str) else set(family)
        unknown = families - set(FAMILIES)
        if unknown:
            raise ValueError(f"Unknown family {sorted(unknown)}; families are {list(FAMILIES)}")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}; kinds are {list(KINDS)}")
    order = {f: i for i, f in enumerate(FAMILIES)}
    found = [info for info in _table().values()
             if (families is None or info.family in families)
             and (kind is None or info.kind == kind)
             and (metric is None or info.metric == metric)
             and (symmetric is None or info.symmetric == symmetric)
             and (input is None or info.input == input)]
    found.sort(key=lambda info: order[info.family])
    return [info.name for info in found]


def to_distance(name: str, values: Any) -> Any:
    """Turn values of a measure into distances: 0 for identical, larger for less alike.

    A distance is returned unchanged. A similarity is converted by the rule in
    its metadata: 1 - s when its maximum is 1, (1 - s) / 2 when it lies in
    [-1, 1], max - s when it is bounded above by another value.

    Args:
        name: The measure the values came from.
        values: A float or an array of values.

    Returns:
        A float for a float, an array for an array. NaN stays NaN.

    Raises:
        ValueError: For a similarity with no upper bound (an inner product, a
            local alignment score), which has no distance of this kind.
    """
    info = get_metric_info(name)
    if info.kind == "distance":
        return values
    if info.conversion is None:
        raise ValueError(
            f"{info.name!r} is a similarity with no upper bound, so it has no "
            "distance of the form max - s; rank by it directly instead.")
    array = np.asarray(values, dtype=np.float64)
    if info.conversion == "(1-s)/2":
        result = (1.0 - array) / 2.0
    else:
        result = info.range[1] - array
    return float(result) if np.ndim(values) == 0 else result
