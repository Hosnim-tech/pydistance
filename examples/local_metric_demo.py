# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""
Demo for Local Adaptive Metric Distance.

This script demonstrates:
1. Generating multi-modal data where each cluster has a different covariance structure.
   - Cluster 1: Horizontal spread
   - Cluster 2: Vertical spread
   - Cluster 3: Spherical
2. Fitting a Local Adaptive Metric (piecewise constant Mahalanobis).
3. Comparing it with Global Euclidean distance.
"""

import os

import numpy as np
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# plt.show() blocks until the window is closed, which hangs the demo when it is
# run non-interactively (CI, a script, a test sweep). Set DISTMEASURES_NO_PLOT=1
# to compute and print everything while skipping the figures.
SHOW_PLOTS = HAS_MATPLOTLIB and not os.environ.get("DISTMEASURES_NO_PLOT")

from distmeasures.learned import LocalAdaptiveMetricDistance
from distmeasures.numeric import euclidean_distance

def generate_multi_covariance_data(n_per_cluster=100, seed=42):
    """Three clusters with different covariances, and two classes in each.

    Returns X, the cluster of each point (for plotting and for picking pairs),
    and the class labels the metric is fitted on. RCA, which learns each
    region's metric, needs at least two classes in a region to form chunklets:
    with one class per cluster most regions could not fit and fell back to the
    global metric, warning as they did.
    """
    rng = np.random.RandomState(seed)

    # Cluster 1: Horizontal (stretched X)
    X1 = rng.randn(n_per_cluster, 2) @ np.array([[3, 0], [0, 0.5]]) + np.array([0, 0])

    # Cluster 2: Vertical (stretched Y)
    X2 = rng.randn(n_per_cluster, 2) @ np.array([[0.5, 0], [0, 3]]) + np.array([10, 10])

    # Cluster 3: Spherical. Far enough from cluster 1's long horizontal tail
    # that the three regions are the three clusters; at (10, 0) a stray point
    # landed in the wrong region as a class of one.
    X3 = rng.randn(n_per_cluster, 2) * 1.5 + np.array([20, 0])

    X = np.vstack([X1, X2, X3])
    cluster = np.repeat([0, 1, 2], n_per_cluster)
    labels = 2 * cluster + np.arange(len(X)) % 2
    return X, cluster, labels

def plot_data(X, y, title):
    if not SHOW_PLOTS:
        reason = "matplotlib not installed" if not HAS_MATPLOTLIB else "DISTMEASURES_NO_PLOT set"
        print(f"Skipping plot '{title}' ({reason})")
        return
        
    plt.figure(figsize=(8, 6))
    colors = ['r', 'g', 'b']
    markers = ['x', 'o', 's']
    
    for k in np.unique(y):
        mask = (y == k)
        plt.scatter(
            X[mask, 0], X[mask, 1], 
            c=colors[int(k)], marker=markers[int(k)], 
            label=f'Cluster {int(k)}', alpha=0.6
        )
    
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.show()

def main():
    print("Generating multi-modal data with different covariances...")
    X, y, labels = generate_multi_covariance_data(n_per_cluster=50)
    plot_data(X, y, "Original Data Distribution")

    # 1. Fit Local Adaptive Metric
    # We ask for 3 regions and use 'mahalanobis' (RCA) as the base metric.
    # This means each region will learn its own inverse covariance matrix.
    print("\nFitting Local Adaptive Metric (3 regions, base='mahalanobis')...")
    lamd = LocalAdaptiveMetricDistance(
        n_regions=3,
        base_metric='mahalanobis',
        min_samples_per_region=10,
        random_state=42
    )
    lamd.fit(X, labels)

    print(f"Model fitted: {type(lamd).__name__}")
    # len(region_metrics_) is 3 whether or not each region actually learned
    # anything: a region that cannot fit stores the global metric instead.
    # Counting the distinct objects says which did; with two classes in every
    # cluster, all three do.
    learned = sum(1 for m in lamd.region_metrics_ if m is not lamd.global_metric_)
    print(f"Regions: {len(lamd.region_metrics_)}  "
          f"({learned} learned locally, "
          f"{len(lamd.region_metrics_) - learned} fell back to the global metric)")
    
    # 2. Evaluate Improvement
    # We'll pick pairs of points within clusters and check their distances.
    # In a proper Mahalanobis space, the 'distance' roughly corresponds to 
    # the number of standard deviations.
    
    print("\n--- Distance Sample Comparisons ---")
    
    # Helper to print stats
    def print_pair_dist(idx1, idx2, desc):
        p1, p2 = X[idx1], X[idx2]
        d_eucl = euclidean_distance(p1, p2)
        d_local = lamd.compute(p1, p2)
        print(f"{desc:30s} | Eucl: {d_eucl:.4f} | Local: {d_local:.4f}")

    # Cluster 0 (Horizontal): Check horizontal vs vertical pair
    # A horizontal pair should be 'closer' relative to the spread than a vertical pair of same Euclidean length?
    # Actually, Mahalanobis normalizes variance. So high variance directions get shrunk.
    # Distance = (x-y) M (x-y). If Var is high, M is small. 
    # So moving 1 unit in high-var direction costs LESS distance than 1 unit in low-var direction.
    
    indices_c0 = np.where(y == 0)[0]
    indices_c1 = np.where(y == 1)[0]

    # For reproducible results: the pairs printed below are sampled.
    np.random.seed(42)
    
    # Sample random pairs from Cluster 0
    print("Random pairs from Cluster 0 (Horizontal Spread):")
    for _ in range(3):
        i, j = np.random.choice(indices_c0, 2, replace=False)
        print_pair_dist(i, j, "Cluster 0 Pair")

    # Sample random pairs from Cluster 1 (Vertical Spread)
    print("\nRandom pairs from Cluster 1 (Vertical Spread):")
    for _ in range(3):
        i, j = np.random.choice(indices_c1, 2, replace=False)
        print_pair_dist(i, j, "Cluster 1 Pair")
        
    print("\nDone. Each region learned its own metric, so distances within a "
          "cluster follow that cluster's spread rather than the global one.")

if __name__ == "__main__":
    main()
