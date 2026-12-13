# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Integration example showing how to use Information-Theoretic metrics (MI, VI, JE)."""

import numpy as np
from distmeasures.information import (
    mutual_information_similarity,
    variation_of_information_distance,
    joint_entropy_distance
)

def example_basic_usage():
    """Example of basic MI, VI, and JE computation."""
    print("=== Basic Information Metrics Usage ===")
    
    # Example 1: Identical variables
    x_id = np.array([0, 0, 1, 1, 2, 2])
    y_id = x_id.copy()
    
    print("\n1. Identical Variables:")
    print(f"X: {x_id}")
    print(f"Y: {y_id}")
    
    mi = mutual_information_similarity(x_id, y_id, base='2')
    vi = variation_of_information_distance(x_id, y_id, base='2')
    je = joint_entropy_distance(x_id, y_id, base='2')
    
    print(f"Mutual Information (Similarity): {mi:.4f} bits (Maximal = H(X))")
    print(f"Variation of Info (Distance):    {vi:.4f} bits (Minimal = 0)")
    print(f"Joint Entropy (Total Info):      {je:.4f} bits (= H(X))")
    
    # Example 2: Independent variables
    x_ind = np.array([0, 0, 1, 1])
    y_ind = np.array([0, 1, 0, 1])
    
    print("\n2. Independent Variables:")
    print(f"X: {x_ind}")
    print(f"Y: {y_ind}")
    
    mi = mutual_information_similarity(x_ind, y_ind, base='2')
    vi = variation_of_information_distance(x_ind, y_ind, base='2')
    je = joint_entropy_distance(x_ind, y_ind, base='2')
    
    print(f"Mutual Information (Similarity): {mi:.4f} bits (Minimal ~ 0)")
    print(f"Variation of Info (Distance):    {vi:.4f} bits (Maximal = H(X)+H(Y))")
    print(f"Joint Entropy (Total Info):      {je:.4f} bits (= H(X)+H(Y))")


def example_relationships():
    """Demonstrate the mathematical relationships between metrics."""
    print("\n=== Mathematical Relationships ===")
    
    x = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    y = np.array([0, 1, 0, 1, 0, 1, 2, 2])
    
    print(f"X: {x}")
    print(f"Y: {y}")
    
    # Calculate all metrics
    mi = mutual_information_similarity(x, y, base='2')
    vi = variation_of_information_distance(x, y, base='2')
    je = joint_entropy_distance(x, y, base='2')
    
    # Also need individual entropies
    from distmeasures.utils.information_utils import compute_entropy_from_samples
    h_x = compute_entropy_from_samples(x, base='2')
    h_y = compute_entropy_from_samples(y, base='2')
    
    print("\nCalculated Values:")
    print(f"H(X)    = {h_x:.4f}")
    print(f"H(Y)    = {h_y:.4f}")
    print(f"H(X,Y)  = {je:.4f}")
    print(f"I(X;Y)  = {mi:.4f}")
    print(f"VI(X,Y) = {vi:.4f}")
    
    print("\nVerifying Relationships:")
    
    # 1. H(X,Y) = H(X) + H(Y) - I(X;Y)
    rel1 = h_x + h_y - mi
    print(f"1. H(X) + H(Y) - I(X;Y) = {rel1:.4f}  (Should match H(X,Y): {je:.4f})")
    
    # 2. VI(X,Y) = H(X,Y) - I(X;Y)
    rel2 = je - mi
    print(f"2. H(X,Y) - I(X;Y)      = {rel2:.4f}  (Should match VI(X,Y): {vi:.4f})")
    
    # 3. VI(X,Y) = 2*H(X,Y) - H(X) - H(Y)
    rel3 = 2*je - h_x - h_y
    print(f"3. 2H(X,Y) - H(X) - H(Y) = {rel3:.4f}  (Should match VI(X,Y): {vi:.4f})")


def example_normalization():
    """Example of normalized metrics."""
    print("\n=== Normalization Examples ===")
    
    x = np.array([0, 0, 1, 1, 2, 2])
    y = x.copy()
    
    print("Identical Variables (Perfect Match):")
    
    # Normalized MI (NMI) - should be 1.0
    nmi_arith = mutual_information_similarity(x, y, normalize='arithmetic')
    nmi_geo = mutual_information_similarity(x, y, normalize='geometric')
    nmi_min = mutual_information_similarity(x, y, normalize='min')
    
    print(f"NMI (Arithmetic): {nmi_arith:.4f}")
    print(f"NMI (Geometric):  {nmi_geo:.4f}")
    print(f"NMI (Min):        {nmi_min:.4f}")
    
    # Normalized VI - should be 0.0
    nvi = variation_of_information_distance(x, y, normalize=True)
    print(f"Normalized VI:    {nvi:.4f}")


def example_pairwise_matrix():
    """Example of pairwise computation for multiple variables."""
    print("\n=== Pairwise Matrix Computation ===")
    
    # Create 3 variables (columns)
    # Col 0: Random
    # Col 1: Copy of Col 0 (Identical)
    # Col 2: Independent Random
    
    n_samples = 100
    np.random.seed(42)
    c0 = np.random.randint(0, 3, n_samples)
    c1 = c0.copy()
    c2 = np.random.randint(0, 3, n_samples)
    
    data = np.column_stack([c0, c1, c2])
    labels = ["Var0", "Var1(Copy)", "Var2(Indep)"]
    
    print(f"Data shape: {data.shape} ({n_samples} samples, 3 variables)")
    
    # Compute Matrices. The variables are columns, so axis=1: with the
    # default axis=0 each row is a variable, as in every other metric.
    mi_matrix = mutual_information_similarity(data, axis=1, normalize='arithmetic')
    vi_matrix = variation_of_information_distance(data, axis=1, normalize=True)
    
    print("\nNormalized Mutual Information Matrix (Similarity):")
    print(f"{'':>12} {'Var0':>10} {'Var1':>10} {'Var2':>10}")
    for i, row in enumerate(mi_matrix):
        print(f"{labels[i]:>12} {row[0]:.4f}     {row[1]:.4f}     {row[2]:.4f}")
        
    print("\nNormalized Variation of Information Matrix (Distance):")
    print(f"{'':>12} {'Var0':>10} {'Var1':>10} {'Var2':>10}")
    for i, row in enumerate(vi_matrix):
        print(f"{labels[i]:>12} {row[0]:.4f}     {row[1]:.4f}     {row[2]:.4f}")


def example_clustering_comparison():
    """Real-world example: Comparing clustering results."""
    print("\n=== Clustering Comparison (Ground Truth vs Prediction) ===")
    
    # True labels (Ground Truth)
    true_labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    
    # Perfect clustering
    pred_perfect = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    
    # Good clustering (label permutation + minor error)
    # Permutation: 0->1, 1->2, 2->0 (metrics should handle this!)
    pred_good = np.array([1, 1, 1, 2, 2, 0, 0, 0, 2]) 
    
    # Bad clustering (random)
    pred_bad = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    
    print("Metrics handle label permutations naturally!")
    
    predictions = {
        "Perfect": pred_perfect,
        "Good (Permuted)": pred_good,
        "Bad": pred_bad
    }
    
    for name, pred in predictions.items():
        nmi = mutual_information_similarity(true_labels, pred, normalize='arithmetic')
        vi = variation_of_information_distance(true_labels, pred, normalize=True)
        print(f"\nPrediction: {name}")
        print(f"  NMI score: {nmi:.4f} (Higher is better)")
        print(f"  VI score:  {vi:.4f} (Lower is better)")


if __name__ == "__main__":
    example_basic_usage()
    example_relationships()
    example_normalization()
    example_pairwise_matrix()
    example_clustering_comparison()
    
    print("\n" + "="*50)
    print("Information Metrics Demo Completed Successfully!")
    print("="*50)
