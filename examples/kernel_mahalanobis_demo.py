# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""
Demo for Kernel Mahalanobis Distance.

This script demonstrates:
1. Using Kernel Mahalanobis Distance on non-linear data (concentric circles).
2. Comparison with standard Euclidean distance.
3. Using Kernel LMNN for supervised metric learning in feature space.
4. Visualizing the separation in the learned feature space.
"""

import os

import numpy as np
from sklearn.datasets import make_circles
from distmeasures.learned import KernelMahalanobisDistance
from distmeasures.numeric import euclidean_distance
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# plt.show() blocks until the window is closed, which hangs the demo when it is
# run non-interactively (CI, a script, a test sweep). Set DISTMEASURES_NO_PLOT=1
# to compute and print everything while skipping the figures.
SHOW_PLOTS = HAS_MATPLOTLIB and not os.environ.get("DISTMEASURES_NO_PLOT")

def plot_separation(X, y, title):
    if not SHOW_PLOTS:
        reason = "matplotlib not installed" if not HAS_MATPLOTLIB else "DISTMEASURES_NO_PLOT set"
        print(f"Skipping plot '{title}' ({reason})")
        return
        
    plt.figure(figsize=(8, 6))
    plt.scatter(X[y==0, 0], X[y==0, 1], c='red', marker='x', label='Class 0')
    plt.scatter(X[y==1, 0], X[y==1, 1], c='blue', marker='o', label='Class 1')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    # 1. Generate Non-Linear Data (Concentric Circles)
    print("Generating non-linear data (concentric circles)...")
    X, y = make_circles(n_samples=200, factor=0.3, noise=0.05, random_state=42)
    
    # 2. Euclidean Distance (Baseline)
    # Pick a point in the inner circle (class 1)
    inner_idx = np.where(y == 1)[0][0]
    inner_point = X[inner_idx]
    
    # Pick a point in the outer circle (class 0) - paradoxically might be "close" in Euclidean
    outer_idx = np.where(y == 0)[0][0]
    outer_point = X[outer_idx]
    
    dist_eucl = euclidean_distance(inner_point, outer_point)
    print(f"\nEuclidean Distance between inner and outer point: {dist_eucl:.4f}")
    
    # 3. Kernel Mahalanobis (RBF - Unsupervised/Whitening)
    print("\nFitting Kernel Mahalanobis (RBF)...")
    # Gamma controls the RBF width. 
    kmd = KernelMahalanobisDistance(kernel='rbf', gamma=2.0)
    kmd.fit(X, y)
    
    dist_kernel = kmd.compute(inner_point, outer_point)
    print(f"Kernel Mahalanobis Distance (RBF): {dist_kernel:.4f}")
    
    # Transform data to see what happened
    Z = kmd.transform(X)
    print(f"Transformed data shape: {Z.shape}")
    
    # 4. Kernel LMNN (Supervised)
    print("\nFitting Kernel LMNN (Supervised)...")
    # Learns a metric in the RBF kernel space to further separate classes
    klmnn = KernelMahalanobisDistance(
        kernel='rbf', 
        gamma=2.0, 
        base_metric='lmnn',
        base_metric_params={'k': 3, 'max_iter': 50}
    )
    klmnn.fit(X, y)
    
    dist_klmnn = klmnn.compute(inner_point, outer_point)
    print(f"Kernel LMNN Distance: {dist_klmnn:.4f}")
    
    # 5. Compare Intra/Inter class statistics
    print("\n--- Statistics (Avg Distances) ---")
    
    def get_stats(metric_func, name):
        intra = []
        inter = []
        # Same 50 pairs for every metric. Without this each row below was
        # measured on a different sample, so the three ratios were not
        # strictly comparable - and they changed on every run.
        np.random.seed(42)
        indices = np.random.choice(len(X), 50, replace=False)
        for i in indices:
            for j in indices:
                if i >= j:
                    continue
                d = metric_func(X[i], X[j])
                if y[i] == y[j]:
                    intra.append(d)
                else:
                    inter.append(d)
        print(f"{name}: Intra={np.mean(intra):.4f}, Inter={np.mean(inter):.4f}, Ratio={np.mean(inter)/np.mean(intra):.2f}")

    get_stats(lambda a, b: euclidean_distance(a, b), "Euclidean")
    get_stats(lambda a, b: kmd.compute(a, b), "Kernel Mahalanobis")
    get_stats(lambda a, b: klmnn.compute(a, b), "Kernel LMNN")

    print("\nDone! Kernel methods successfully map non-linear data to a space where classes are better separated.")

if __name__ == "__main__":
    main()
