# Changelog

## 0.1.0 (2026-12-12)

First release of distmeasures for Python.

- 91 distance and similarity measures in 13 families: numeric, angular,
  binary, categorical, mixed, distribution, sample, information, structure,
  text, time series, geographic and learned.
- One entry point, `get_distance`, which infers the computation mode
  (point-to-point, point-to-array, array-to-array, pairwise) from the shape of
  the input; `cross_distance`, `nearest` and `dataset_statistics` for whole
  datasets.
- `DistanceKNNClassifier`, scikit-learn adapters and `compare_metrics`, which
  ranks measures by cross-validated accuracy on labelled data.
- Metadata for every measure through `get_metric_info`: polarity, range,
  metric axioms, conversion to a distance, reference and notes.
- Learned metrics (LMNN, NCA, RCA, kernel and local) saved as pickle-free
  `.npz` archives, which the R package distmeasures reads and writes too.
- Optional numba compiles the string and time-series dynamic programs, with
  identical results.
- The categorical measures `iof`, `of` and `lin` use base-10 logarithms, as
  their notes and docstrings state; nomclust uses the natural logarithm.
