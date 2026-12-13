# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""
LMNN Distance Demo - Large Margin Nearest Neighbor
===================================================

This example demonstrates how to use the LMNN (Large Margin Nearest Neighbor)
learned distance metric. LMNN learns a linear transformation optimized for
k-NN classification by:

1. Pulling same-class neighbors close
2. Pushing different-class points away with a margin

The learned metric improves k-NN classification performance.
"""

import numpy as np
import time
from distmeasures.learned import LMNNDistance


def generate_sample_data():
    """Generate sample classification data with 3 classes."""
    np.random.seed(42)
    
    # Create 3 overlapping clusters
    n_per_class = 30
    
    # Class 0: centered at origin
    X0 = np.random.randn(n_per_class, 4) * 1.5 + np.array([0, 0, 0, 0])
    
    # Class 1: shifted cluster
    X1 = np.random.randn(n_per_class, 4) * 1.5 + np.array([3, 3, 0, 0])
    
    # Class 2: another shifted cluster (overlaps with class 1)
    X2 = np.random.randn(n_per_class, 4) * 1.5 + np.array([4, 1, 3, 3])
    
    X = np.vstack([X0, X1, X2])
    y = np.array([0] * n_per_class + [1] * n_per_class + [2] * n_per_class)
    
    return X, y


def example_basic_usage():
    """Basic LMNN usage example."""
    print("=" * 60)
    print("Example 1: Basic LMNN Usage")
    print("=" * 60)
    
    X, y = generate_sample_data()
    print(f"Data shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")
    print(f"Samples per class: {np.bincount(y)}")
    
    # Create and fit LMNN
    print("\nFitting LMNN (k=3, max_iter=50)...")
    lmnn = LMNNDistance(k=3, max_iter=50, verbose=False)
    
    start_time = time.time()
    lmnn.fit(X, y)
    fit_time = time.time() - start_time
    
    print(f"Fitting completed in {fit_time:.3f} seconds")
    print(f"Iterations: {lmnn.n_iter_}")
    print(f"Final loss: {lmnn.loss_history_[-1]:.4f}")
    
    # Compute distances
    print("\nComputing distances:")
    d_same = lmnn.compute(X[0], X[1])  # Both class 0
    d_diff = lmnn.compute(X[0], X[40])  # Different classes
    
    print(f"  Distance (same class): {d_same:.4f}")
    print(f"  Distance (diff class): {d_diff:.4f}")
    print(f"  Ratio: {d_diff / d_same:.2f}x")


def example_compare_euclidean():
    """Compare LMNN with Euclidean distance."""
    print("\n" + "=" * 60)
    print("Example 2: LMNN vs Euclidean Distance")
    print("=" * 60)
    
    X, y = generate_sample_data()
    
    # Fit LMNN
    lmnn = LMNNDistance(k=3, max_iter=50)
    lmnn.fit(X, y)
    
    # Compute comparison
    print("\nComparing intra-class vs inter-class distances:")
    print("-" * 50)
    
    # Sample some distances
    class_0_idx = np.where(y == 0)[0][:5]
    class_1_idx = np.where(y == 1)[0][:5]
    
    eucl_intra, eucl_inter = [], []
    lmnn_intra, lmnn_inter = [], []
    
    for i in class_0_idx:
        for j in class_0_idx:
            if i < j:
                # Euclidean distance
                eucl_intra.append(np.sqrt(np.sum((X[i] - X[j])**2)))
                # LMNN distance
                lmnn_intra.append(lmnn.compute(X[i], X[j]))
        
        for j in class_1_idx:
            eucl_inter.append(np.sqrt(np.sum((X[i] - X[j])**2)))
            lmnn_inter.append(lmnn.compute(X[i], X[j]))
    
    print(f"Euclidean - Intra-class mean: {np.mean(eucl_intra):.3f}")
    print(f"Euclidean - Inter-class mean: {np.mean(eucl_inter):.3f}")
    print(f"Euclidean - Ratio: {np.mean(eucl_inter) / np.mean(eucl_intra):.2f}x")
    print()
    print(f"LMNN - Intra-class mean: {np.mean(lmnn_intra):.3f}")
    print(f"LMNN - Inter-class mean: {np.mean(lmnn_inter):.3f}")
    print(f"LMNN - Ratio: {np.mean(lmnn_inter) / np.mean(lmnn_intra):.2f}x")
    print("\n=> LMNN increases separation between classes!")


def example_knn_improvement():
    """Show k-NN accuracy improvement with LMNN."""
    print("\n" + "=" * 60)
    print("Example 3: k-NN Classification Improvement")
    print("=" * 60)
    
    X, y = generate_sample_data()
    n = len(y)
    
    # Split into train and test
    np.random.seed(123)
    perm = np.random.permutation(n)
    train_idx = perm[:int(0.7 * n)]
    test_idx = perm[int(0.7 * n):]
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    # Fit LMNN
    lmnn = LMNNDistance(k=3, max_iter=50)
    lmnn.fit(X_train, y_train)
    
    # Simple k-NN function
    def knn_predict(X_train, y_train, X_test, k, distance_func):
        predictions = []
        for x in X_test:
            dists = [distance_func(x, x_tr) for x_tr in X_train]
            nearest_idx = np.argsort(dists)[:k]
            nearest_labels = y_train[nearest_idx]
            pred = np.bincount(nearest_labels).argmax()
            predictions.append(pred)
        return np.array(predictions)
    
    # Euclidean k-NN
    def euclidean_dist(a, b):
        return np.sqrt(np.sum((a - b)**2))
    
    print("\nRunning k-NN with Euclidean distance...")
    pred_eucl = knn_predict(X_train, y_train, X_test, k=3, distance_func=euclidean_dist)
    acc_eucl = np.mean(pred_eucl == y_test) * 100
    
    print("Running k-NN with LMNN distance...")
    pred_lmnn = knn_predict(X_train, y_train, X_test, k=3, distance_func=lmnn.compute)
    acc_lmnn = np.mean(pred_lmnn == y_test) * 100
    
    print("\nResults (k=3):")
    print(f"  Euclidean k-NN accuracy: {acc_eucl:.1f}%")
    print(f"  LMNN k-NN accuracy: {acc_lmnn:.1f}%")
    print(f"  Improvement: +{acc_lmnn - acc_eucl:.1f}%")


def example_transform():
    """Demonstrate the transform method."""
    print("\n" + "=" * 60)
    print("Example 4: Data Transformation")
    print("=" * 60)
    
    X, y = generate_sample_data()
    
    # Fit LMNN with dimensionality reduction
    lmnn = LMNNDistance(k=3, n_components=2, max_iter=50)
    lmnn.fit(X, y)
    
    print(f"Original dimensionality: {X.shape[1]}")
    print(f"Reduced dimensionality: {lmnn.L_.shape[0]}")
    
    # Transform data
    X_transformed = lmnn.transform(X)
    
    print(f"\nOriginal data shape: {X.shape}")
    print(f"Transformed data shape: {X_transformed.shape}")
    
    # Verify distance equivalence
    print("\nVerifying distance equivalence:")
    lmnn_dist = lmnn.compute(X[0], X[1])
    eucl_trans = np.sqrt(np.sum((X_transformed[0] - X_transformed[1])**2))
    print(f"  LMNN distance (original space): {lmnn_dist:.6f}")
    print(f"  Euclidean distance (transformed): {eucl_trans:.6f}")
    print(f"  Match: {np.isclose(lmnn_dist, eucl_trans)}")


def example_pairwise():
    """Demonstrate pairwise distance computation."""
    print("\n" + "=" * 60)
    print("Example 5: Pairwise Distance Matrix")
    print("=" * 60)
    
    X, y = generate_sample_data()
    
    # Fit LMNN
    lmnn = LMNNDistance(k=3, max_iter=30)
    lmnn.fit(X, y)
    
    # Compute pairwise distances for a subset
    X_subset = X[:15]  # First 15 points (5 from each class)
    
    print(f"Computing pairwise distances for {len(X_subset)} points...")
    
    start_time = time.time()
    dist_matrix = lmnn.compute(X_subset)
    compute_time = time.time() - start_time
    
    print(f"Computation time: {compute_time:.4f} seconds")
    print(f"Distance matrix shape: {dist_matrix.shape}")
    print("\nDistance matrix properties:")
    print(f"  Symmetric: {np.allclose(dist_matrix, dist_matrix.T)}")
    print(f"  Diagonal zeros: {np.allclose(np.diag(dist_matrix), 0)}")
    print(f"  Min off-diagonal: {np.min(dist_matrix[~np.eye(len(dist_matrix), dtype=bool)]):.4f}")
    print(f"  Max: {np.max(dist_matrix):.4f}")


def example_save_load():
    """Demonstrate saving and loading models."""
    print("\n" + "=" * 60)
    print("Example 6: Saving and Loading Models")
    print("=" * 60)
    
    import tempfile
    import os
    
    X, y = generate_sample_data()
    
    # Fit LMNN
    lmnn = LMNNDistance(k=3, max_iter=30)
    lmnn.fit(X, y)
    
    # Compute some distances
    d1 = lmnn.compute(X[0], X[1])
    d2 = lmnn.compute(X[0], X[40])
    
    print("Original model distances:")
    print(f"  d(X[0], X[1]): {d1:.6f}")
    print(f"  d(X[0], X[40]): {d2:.6f}")
    
    # Save and load
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "lmnn_model.npz")
        
        print(f"\nSaving model to {path}...")
        lmnn.save(path)
        
        print("Loading model...")
        loaded = LMNNDistance.load(path)
        
        # Verify same distances
        d1_loaded = loaded.compute(X[0], X[1])
        d2_loaded = loaded.compute(X[0], X[40])
        
        print("\nLoaded model distances:")
        print(f"  d(X[0], X[1]): {d1_loaded:.6f}")
        print(f"  d(X[0], X[40]): {d2_loaded:.6f}")
        
        print(f"\nDistances match: {np.isclose(d1, d1_loaded) and np.isclose(d2, d2_loaded)}")


def example_learned_matrix():
    """Examine the learned Mahalanobis matrix."""
    print("\n" + "=" * 60)
    print("Example 7: Examining Learned Metric")
    print("=" * 60)
    
    X, y = generate_sample_data()
    
    # Fit LMNN
    lmnn = LMNNDistance(k=3, max_iter=50)
    lmnn.fit(X, y)
    
    # Get matrices
    L = lmnn.get_transformation_matrix()
    M = lmnn.get_mahalanobis_matrix()
    
    print(f"Transformation matrix L shape: {L.shape}")
    print(f"Mahalanobis matrix M shape: {M.shape}")
    
    # Verify M = L^T @ L
    M_computed = L.T @ L
    print(f"\nM equals L^T @ L: {np.allclose(M, M_computed)}")
    
    # Check PSD property
    eigenvalues = np.linalg.eigvalsh(M)
    print("\nEigenvalues of M (should be non-negative):")
    print(f"  Min: {eigenvalues.min():.6f}")
    print(f"  Max: {eigenvalues.max():.6f}")
    
    print("\nLearned metric emphasizes certain directions in feature space")
    print("for better class separation.")


if __name__ == "__main__":
    example_basic_usage()
    example_compare_euclidean()
    example_knn_improvement()
    example_transform()
    example_pairwise()
    example_save_load()
    example_learned_matrix()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
