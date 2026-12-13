# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Registry for mapping distance names to classes with lazy loading."""

from typing import Any
import difflib
import importlib
from .base import BaseDistance


# Lazy registry: maps names to (module_path, class_name) tuples
DISTANCE_REGISTRY: dict[str, tuple[str, str]] = {}

# Cache for loaded classes to avoid repeated imports
_LOADED_CLASSES: dict[str, type[BaseDistance]] = {}


def _load_distance_class(name: str) -> type[BaseDistance]:
    """Lazily load a distance class by name."""
    if name in _LOADED_CLASSES:
        return _LOADED_CLASSES[name]

    if name not in DISTANCE_REGISTRY:
        name = _resolve_name(name)
        if name in _LOADED_CLASSES:
            return _LOADED_CLASSES[name]

    module_path, class_name = DISTANCE_REGISTRY[name]

    try:
        module = importlib.import_module(module_path)
        distance_class = getattr(module, class_name)

        # Cache the loaded class
        _LOADED_CLASSES[name] = distance_class
        return distance_class

    except (ImportError, AttributeError) as e:
        raise ImportError(f"Could not load distance '{name}' from {module_path}.{class_name}: {e}")


def _resolve_name(name: str) -> str:
    """Registered name for a lookup that missed: case and dashes are forgiven.

    "Euclidean", "JARO-WINKLER" and "Jaro Winkler" all find their metric. When
    nothing matches, the error suggests the closest names instead of listing
    all of them.
    """
    if isinstance(name, str):
        wanted = name.strip().lower().replace("-", "_").replace(" ", "_")
        matches = [known for known in DISTANCE_REGISTRY if known.lower() == wanted]
        if len(matches) == 1:
            return matches[0]
        close = difflib.get_close_matches(wanted, [k.lower() for k in DISTANCE_REGISTRY], n=3)
        lookup = {k.lower(): k for k in DISTANCE_REGISTRY}
        suggestions = [lookup[c] for c in close]
    else:
        suggestions = []
    hint = (f" Did you mean {' or '.join(repr(s) for s in suggestions)}?"
            if suggestions else "")
    raise ValueError(
        f"Unknown distance {name!r}.{hint} "
        "get_available_distances() lists every registered name."
    )


def register_distance(name: str,
                      distance_class: type[BaseDistance] | None = None,
                      module_path: str | None = None,
                      class_name: str | None = None) -> None:
    """
    Register a distance metric.

    Two ways to register:
    1. With loaded class: register_distance("euclidean", EuclideanDistance)
    2. With lazy loading: register_distance("euclidean", module_path="distmeasures.numeric.euclidean", class_name="EuclideanDistance")
    """
    if distance_class is not None:
        if not isinstance(distance_class, type):
            # Almost always the lazy form written positionally, which puts the
            # module path here. issubclass reported that as "arg 1 must be a
            # class", which says nothing about how to call this.
            raise TypeError(
                f"distance_class must be a class, got {distance_class!r}. "
                "To register lazily, pass module_path= and class_name= by keyword."
            )
        if not issubclass(distance_class, BaseDistance):
            raise TypeError("Distance class must inherit from BaseDistance")
        _LOADED_CLASSES[name] = distance_class
        DISTANCE_REGISTRY[name] = (distance_class.__module__, distance_class.__name__)
    elif module_path and class_name:
        DISTANCE_REGISTRY[name] = (module_path, class_name)
        # A name registered before may already sit in the loaded-class cache,
        # which _load_distance_class consults before the registry. Without
        # this, re-registering lazily is silently ignored for any name that
        # has already been used.
        _LOADED_CLASSES.pop(name, None)
    else:
        raise ValueError("Must provide either distance_class or both module_path and class_name")


def get_available_distances() -> list:
    """Get list of available distance metrics."""
    return list(DISTANCE_REGISTRY.keys())


def get_distance(name: str, *args, **kwargs) -> float | Any:
    """
    Get and compute distance using registered distance metric with lazy loading.

    Args:
        name: Name of the distance metric
        *args: Arguments to pass to the distance compute method
        **kwargs: Keyword arguments to pass to the distance compute method (including axis and metric-specific parameters)

    Returns:
        Computed distance(s)

    Examples:
        >>> from distmeasures import get_distance
        >>> distance = get_distance("euclidean", [1, 2], [3, 4])
        >>> print(distance)

        >>> X = [[1, 2], [3, 4]]
        >>> Y = [[5, 6], [7, 8]]
        >>> distances = get_distance("euclidean", X, Y, axis=1)

        >>> distance = get_distance("minkowski", [1, 2], [3, 4], p=3)
    """
    distance_class = _load_distance_class(name)
    distance_instance = distance_class()
    return distance_instance.compute(*args, **kwargs)


def _initialize_known_distances():
    """Initialize the registry with known distances."""
    DISTANCE_REGISTRY.update({
        # Numeric distances
        "euclidean": ("distmeasures.numeric.euclidean", "EuclideanDistance"),
        "manhattan": ("distmeasures.numeric.manhattan", "ManhattanDistance"),
        "chebyshev": ("distmeasures.numeric.chebyshev", "ChebyshevDistance"),
        "minkowski": ("distmeasures.numeric.minkowski", "MinkowskiDistance"),
        "mahalanobis": ("distmeasures.numeric.mahalanobis", "MahalanobisDistance"),
        "canberra": ("distmeasures.numeric.canberra", "CanberraDistance"),
        "bray_curtis": ("distmeasures.numeric.bray_curtis", "BrayCurtisDistance"),
        "soergel": ("distmeasures.numeric.soergel", "SoergelDistance"),
        "squared_euclidean": ("distmeasures.numeric.squared_euclidean", "SquaredEuclideanDistance"),
        "chi_squared": ("distmeasures.numeric.chi_squared", "ChiSquaredDistance"),
        "l1_log": ("distmeasures.numeric.l1_log", "L1LogDistance"),
        "seuclidean": ("distmeasures.numeric.seuclidean", "StandardizedEuclideanDistance"),
        
        # Binary similarities
        "jaccard": ("distmeasures.binary.jaccard", "JaccardSimilarity"),
        "dice": ("distmeasures.binary.dice", "DiceSimilarity"),
        "simple_matching": ("distmeasures.binary.simple_matching", "SimpleMatchingSimilarity"),
        "russell_rao": ("distmeasures.binary.russell_rao", "RussellRaoSimilarity"),
        "yule_q": ("distmeasures.binary.yule_q", "YuleQSimilarity"),
        "yule_w": ("distmeasures.binary.yule_w", "YuleWSimilarity"),
        "hamann": ("distmeasures.binary.hamann", "HamannSimilarity"),
        "ochiai_i": ("distmeasures.binary.ochiai_i", "OchiaiISimilarity"),
        "ochiai_ii": ("distmeasures.binary.ochiai_ii", "OchiaiIISimilarity"),
        "baroni_urbani_i": ("distmeasures.binary.baroni_urbani_i", "BaroniUrbaniISimilarity"),
        "baroni_urbani_ii": ("distmeasures.binary.baroni_urbani_ii", "BaroniUrbaniIISimilarity"),
        "sokal_sneath_i": ("distmeasures.binary.sokal_sneath_i", "SokalSneathISimilarity"),
        "sokal_sneath_ii": ("distmeasures.binary.sokal_sneath_ii", "SokalSneathIISimilarity"),
        "sokal_sneath_iii": ("distmeasures.binary.sokal_sneath_iii", "SokalSneathIIISimilarity"),
        "mountford": ("distmeasures.binary.mountford", "MountfordSimilarity"),
        "cole": ("distmeasures.binary.cole", "ColeSimilarity"),
        "roger_tanimoto": ("distmeasures.binary.roger_tanimoto", "RogerTanimotoSimilarity"),
        "goodman_kruskal": ("distmeasures.binary.goodman_kruskal", "GoodmanKruskalSimilarity"),
        "hamming": ("distmeasures.binary.hamming", "HammingDistance"),

        # Angular similarities/distances
        "cosine": ("distmeasures.angular.cosine", "CosineSimilarity"),
        "angular_distance": ("distmeasures.angular.angular_distance", "AngularDistance"),
        "inner_product": ("distmeasures.angular.inner_product", "InnerProductSimilarity"),
        "pearson": ("distmeasures.angular.pearson", "PearsonSimilarity"),
        "correlation": ("distmeasures.angular.correlation_distance", "CorrelationDistance"),

        # Categorical similarities
        "match_mismatch": ("distmeasures.categorical.match_mismatch", "MatchMismatchSimilarity"),
        "overlap_coefficient": ("distmeasures.categorical.overlap_coefficient", "OverlapCoefficientSimilarity"),
        "gower_categorical": ("distmeasures.categorical.gower", "GowerSimilarity"),
        "eskin": ("distmeasures.categorical.eskin", "EskinSimilarity"),
        'iof': ("distmeasures.categorical.iof", "IOFSimilarity"),
        'of': ("distmeasures.categorical.of", "OFSimilarity"),
        'goodall': ("distmeasures.categorical.goodall", "GoodallSimilarity"),
        'gambaryan': ("distmeasures.categorical.gambaryan", "GambaryanSimilarity"),
        'lin': ("distmeasures.categorical.lin", "LinSimilarity"),
        'lin_normalized': ("distmeasures.categorical.lin", "LinNormalizedSimilarity"),
        'smirnov': ("distmeasures.categorical.smirnov", "SmirnovSimilarity"),

        # Distribution-based metrics
        "kullback_leibler": ("distmeasures.distribution.kl", "KullbackLeiblerDivergence"),
        "jensen_shannon": ("distmeasures.distribution.js", "JensenShannonDistance"),
        "hellinger": ("distmeasures.distribution.hellinger", "HellingerDistance"),
        "bhattacharyya": ("distmeasures.distribution.bhattacharyya", "BhattacharyyaDistance"),
        "jeffrey": ("distmeasures.distribution.jeffrey", "JeffreyDivergence"),
        "total_variation": ("distmeasures.distribution.total_variation", "TotalVariationDistance"),
        "vicis_wave_hedges": ("distmeasures.distribution.vicis_wave_hedges", "VicisWaveHedgesDistance"),
        "vicis_symmetric_chi_square": ("distmeasures.distribution.vicis_symmetric_chi_square", "VicisSymmetricChiSquareDistance"),

        # Information-theoretic metrics
        "mutual_information": ("distmeasures.information.mutual_information", "MutualInformationSimilarity"),
        "variation_of_information": ("distmeasures.information.variation_of_information", "VariationOfInformationDistance"),
        "joint_entropy": ("distmeasures.information.joint_entropy", "JointEntropyDistance"),
        "ncd": ("distmeasures.information.ncd", "NormalizedCompressionDistance"),

        # Learned distances
        "lmnn": ("distmeasures.learned.lmnn", "LMNNDistance"),
        "rca": ("distmeasures.learned.rca", "RCADistance"),
        "nca": ("distmeasures.learned.nca", "NCADistance"),
        "kernel": ("distmeasures.learned.kernel", "KernelMahalanobisDistance"),
        "local": ("distmeasures.learned.local", "LocalAdaptiveMetricDistance"),

        # Structure distances
        "edit_distance": ("distmeasures.structure.edit_distance", "EditDistance"),
        "normalized_edit_sum": ("distmeasures.structure.normalized_edit_distance", "NormalizedEditDistanceSum"),
        "normalized_edit_max": ("distmeasures.structure.normalized_edit_distance", "NormalizedEditDistanceMax"),
        "tree_edit": ("distmeasures.structure.tree_edit_distance", "TreeEditDistance"),
        "graph_edit": ("distmeasures.structure.graph_distance", "GraphEditDistance"),
        "damerau_levenshtein": ("distmeasures.structure.damerau_levenshtein", "DamerauLevenshteinDistance"),
        "lcs": ("distmeasures.structure.lcs", "LCSDistance"),
        "smith_waterman": ("distmeasures.structure.smith_waterman", "SmithWatermanSimilarity"),
        "jaro": ("distmeasures.structure.jaro", "JaroSimilarity"),
        "jaro_winkler": ("distmeasures.structure.jaro_winkler", "JaroWinklerSimilarity"),
    })

    # The remaining families, one block each so they can be developed apart.
    DISTANCE_REGISTRY.update({
        # -- mixed: begin --
        "gower": ("distmeasures.mixed.gower", "GowerDistance"),
        "heom": ("distmeasures.mixed.heom", "HEOMDistance"),
        "hvdm": ("distmeasures.mixed.hvdm", "HVDMDistance"),
        # -- mixed: end --
    })

    DISTANCE_REGISTRY.update({
        # -- sample: begin --
        "wasserstein": ("distmeasures.sample.wasserstein", "WassersteinDistance"),
        "energy": ("distmeasures.sample.energy", "EnergyDistance"),
        "mmd": ("distmeasures.sample.mmd", "MMDDistance"),
        # -- sample: end --
    })

    DISTANCE_REGISTRY.update({
        # -- text: begin --
        "levenshtein_similarity": ("distmeasures.text.levenshtein", "LevenshteinSimilarity"),
        "ngram_jaccard": ("distmeasures.text.ngram", "NGramJaccardSimilarity"),
        "ngram_cosine": ("distmeasures.text.ngram", "NGramCosineSimilarity"),
        "string_hamming": ("distmeasures.text.hamming", "StringHammingDistance"),
        "monge_elkan": ("distmeasures.text.monge_elkan", "MongeElkanSimilarity"),
        # -- text: end --
    })

    DISTANCE_REGISTRY.update({
        # -- timeseries: begin --
        "dtw": ("distmeasures.timeseries.dtw", "DTWDistance"),
        "lcss": ("distmeasures.timeseries.lcss", "LCSSDistance"),
        "erp": ("distmeasures.timeseries.erp", "ERPDistance"),
        "discrete_frechet": ("distmeasures.timeseries.frechet", "DiscreteFrechetDistance"),
        # -- timeseries: end --
    })

    DISTANCE_REGISTRY.update({
        # -- geographic: begin --
        "haversine": ("distmeasures.geographic.haversine", "HaversineDistance"),
        "vincenty": ("distmeasures.geographic.vincenty", "VincentyDistance"),
        # -- geographic: end --
    })


# Initialize on import
_initialize_known_distances()
