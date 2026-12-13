# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Integration example showing how to use KL Divergence for probability distributions"""

import numpy as np
import time
from distmeasures import get_distance
from distmeasures.io import (
    normalize_distribution, 
    validate_distribution,
    prepare_distribution_data,
    add_smoothing
)
from distmeasures.distribution import kullback_leibler_divergence


def example_basic_usage():
    """Example of basic KL divergence computation."""
    print("=== Basic KL Divergence Usage ===")
    
    # Two simple probability distributions
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.4, 0.4, 0.2])
    
    # Compute KL(P||Q)
    kl_pq = kullback_leibler_divergence(p, q)
    print(f"P = {p}")
    print(f"Q = {q}")
    print(f"KL(P||Q) = {kl_pq:.6f} nats")
    
    # Demonstrate asymmetry: KL(Q||P) != KL(P||Q)
    kl_qp = kullback_leibler_divergence(q, p)
    print(f"KL(Q||P) = {kl_qp:.6f} nats")
    print(f"Asymmetric: KL(P||Q) != KL(Q||P): {kl_pq:.6f} != {kl_qp:.6f}")
    
    # Using different bases
    kl_bits = kullback_leibler_divergence(p, q, base='2')
    kl_base10 = kullback_leibler_divergence(p, q, base='10')
    print("\nSame divergence in different units:")
    print(f"  Natural log (nats): {kl_pq:.6f}")
    print(f"  Base 2 (bits):      {kl_bits:.6f}")
    print(f"  Base 10:            {kl_base10:.6f}")


def example_normalization():
    """Example of normalizing raw counts to probability distributions."""
    print("\n=== Normalization Examples ===")
    
    # Raw counts (e.g., word frequencies)
    counts1 = np.array([50, 30, 20])
    counts2 = np.array([40, 40, 20])
    
    print(f"Raw counts 1: {counts1}")
    print(f"Raw counts 2: {counts2}")
    
    # Normalize using io module
    p = normalize_distribution(counts1)
    q = normalize_distribution(counts2)
    
    print(f"Normalized P: {p}")
    print(f"Normalized Q: {q}")
    print(f"P sums to: {np.sum(p):.10f}")
    print(f"Q sums to: {np.sum(q):.10f}")
    
    # Compute KL divergence
    kl = kullback_leibler_divergence(p, q)
    print(f"KL(P||Q) = {kl:.6f}")
    
    # Using prepare_distribution_data for auto-normalization
    print("\n--- Using prepare_distribution_data ---")
    p_prep, q_prep = prepare_distribution_data(
        counts1, counts2, 
        normalize=True
    )
    kl_prep = kullback_leibler_divergence(p_prep, q_prep)
    print(f"KL divergence (auto-normalized): {kl_prep:.6f}")


def example_zero_handling():
    """Example demonstrating zero probability handling."""
    print("\n=== Zero Probability Handling ===")
    
    # Case 1: Both have zeros at same position (no problem)
    p1 = np.array([0.5, 0.5, 0.0])
    q1 = np.array([0.4, 0.6, 0.0])
    kl1 = kullback_leibler_divergence(p1, q1)
    print(f"P = {p1}")
    print(f"Q = {q1}")
    print(f"KL(P||Q) = {kl1:.6f} (finite, no issue)")
    
    # Case 2: Q has zero where P has mass (infinite divergence)
    p2 = np.array([0.5, 0.5])
    q2 = np.array([1.0, 0.0])
    kl2 = kullback_leibler_divergence(p2, q2)
    print(f"\nP = {p2}")
    print(f"Q = {q2}")
    print(f"KL(P||Q) = {kl2} (infinite! Q is invalid model for P)")
    
    # Case 3: Using smoothing to avoid infinites
    print("\n--- Using smoothing to avoid infinites ---")
    q2_smoothed = add_smoothing(q2, epsilon=1e-10)
    print(f"Q smoothed = {q2_smoothed}")
    kl2_smoothed = kullback_leibler_divergence(p2, q2_smoothed)
    print(f"KL(P||Q_smoothed) = {kl2_smoothed:.6f} (finite now)")


def example_point_to_array():
    """Example of computing KL from one distribution to many."""
    print("\n=== Point-to-Array Computation ===")
    
    # Reference distribution
    p_ref = np.array([0.5, 0.3, 0.2])
    
    # Multiple candidate distributions
    Q_candidates = np.array([
        [0.5, 0.3, 0.2],  # Same as P
        [0.4, 0.4, 0.2],  # Similar to P
        [0.3, 0.3, 0.4],  # Different from P
        [0.9, 0.05, 0.05],  # Very different from P
    ])
    
    print(f"Reference P: {p_ref}")
    print(f"\nComparing to {Q_candidates.shape[0]} candidate distributions:")
    
    # Compute KL from P to each Q
    kl_values = kullback_leibler_divergence(p_ref, Q_candidates)
    
    for i, (q, kl) in enumerate(zip(Q_candidates, kl_values)):
        print(f"  Q{i}: {q} -> KL(P||Q{i}) = {kl:.6f}")
    
    # Find best model (minimum KL divergence)
    best_idx = np.argmin(kl_values)
    print(f"\nBest model: Q{best_idx} with KL = {kl_values[best_idx]:.6f}")


def example_pairwise_computation():
    """Example of pairwise KL divergence matrix."""
    print("\n=== Pairwise KL Divergence Matrix ===")
    
    # Three distributions
    distributions = np.array([
        [0.7, 0.2, 0.1],  # Distribution A
        [0.5, 0.3, 0.2],  # Distribution B  
        [0.3, 0.3, 0.4],  # Distribution C
    ])
    
    labels = ['A', 'B', 'C']
    
    print("Distributions:")
    for label, dist in zip(labels, distributions):
        print(f"  {label}: {dist}")
    
    # Compute pairwise KL divergences
    kl_matrix = kullback_leibler_divergence(distributions)
    
    print("\nPairwise KL Divergence Matrix:")
    print("(Row i, Col j) = KL(i||j) = 'How different is i from j'")
    print(f"\n{'':>8}", " ".join(f"{label:>8}" for label in labels))
    for i, label in enumerate(labels):
        row_str = " ".join(f"{kl_matrix[i, j]:>8.4f}" for j in range(len(labels)))
        print(f"{label:>8} {row_str}")
    
    print("\nNote: Matrix is ASYMMETRIC!")
    print(f"KL(A||B) = {kl_matrix[0, 1]:.6f}")
    print(f"KL(B||A) = {kl_matrix[1, 0]:.6f}")
    print(f"Diagonal is zero: KL(A||A) = {kl_matrix[0, 0]:.6f}")


def example_model_selection():
    """Example: Using KL divergence for model selection."""
    print("\n=== Model Selection Example ===")
    
    # Observed empirical distribution. The distribution it was drawn from
    # is unknown in practice, which is exactly why the models below are
    # scored against the sample rather than against the truth.
    empirical_dist = np.array([0.48, 0.32, 0.14, 0.06])
    
    # Three competing models
    models = {
        "Uniform": np.array([0.25, 0.25, 0.25, 0.25]),
        "Exponential": np.array([0.5, 0.25, 0.125, 0.125]),
        "Custom": np.array([0.45, 0.35, 0.15, 0.05]),
    }
    
    print(f"Empirical distribution: {empirical_dist}")
    print("\nEvaluating models:")
    
    results = []
    for name, model in models.items():
        # KL(Data||Model) measures how well model fits data
        kl = kullback_leibler_divergence(empirical_dist, model)
        results.append((name, kl))
        print(f"  {name:12s}: KL(Data||Model) = {kl:.6f}")
    
    # Select best model (lowest KL divergence)
    best_model = min(results, key=lambda x: x[1])
    print(f"\nBest model: {best_model[0]} (KL = {best_model[1]:.6f})")
    
    # Also compute reverse (for information)
    print("\nReverse KL (Model||Data) for comparison:")
    for name, model in models.items():
        kl_reverse = kullback_leibler_divergence(model, empirical_dist)
        print(f"  {name:12s}: KL(Model||Data) = {kl_reverse:.6f}")


def example_information_theory():
    """Example demonstrating information-theoretic interpretation."""
    print("\n=== Information-Theoretic Interpretation ===")
    
    # Two similar distributions
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.48, 0.32, 0.2])
    
    print("KL divergence measures 'information loss' or 'surprise'")
    print(f"P (true): {p}")
    print(f"Q (model): {q}")
    
    kl = kullback_leibler_divergence(p, q)
    print(f"\nKL(P||Q) = {kl:.6f} nats")
    print(f"         = {kullback_leibler_divergence(p, q, base='2'):.6f} bits")
    
    print("\nInterpretation:")
    print(f"  - Using Q instead of P costs {kl:.6f} nats of information")
    print(f"  - Q produces {kl:.6f} nats of 'extra surprise' on average")
    print("  - Lower KL = better model fit")
    
    # Demonstrate with very different distributions
    q_bad = np.array([0.9, 0.05, 0.05])
    kl_bad = kullback_leibler_divergence(p, q_bad)
    print(f"\nWith poor model Q_bad = {q_bad}:")
    print(f"KL(P||Q_bad) = {kl_bad:.6f} nats (much higher!)")


def example_axis_operations():
    """Example of axis-specific KL divergence computations."""
    print("\n=== Axis Operations ===")
    
    # Matrix of distributions (each row is a distribution)
    P = np.array([
        [0.5, 0.3, 0.2],
        [0.4, 0.4, 0.2],
        [0.3, 0.3, 0.4],
    ])
    
    Q = np.array([
        [0.48, 0.32, 0.2],
        [0.35, 0.45, 0.2],
        [0.25, 0.35, 0.4],
    ])
    
    print("P distributions (rows):")
    print(P)
    print("\nQ distributions (rows):")
    print(Q)
    
    # Row-wise comparison (default axis=0)
    kl_rows = get_distance("kullback_leibler", P, Q, axis=0)
    print("\nRow-wise KL divergences (axis=0):")
    print("  [KL(P[0]||Q[0]), KL(P[1]||Q[1]), KL(P[2]||Q[2])]")
    print(f"  {kl_rows}")
    
    # Column-wise comparison (axis=1) - less common for distributions
    # This would compare feature distributions across samples
    print("\nNote: axis=1 is supported but less common for distributions")


def example_performance():
    """Example showing performance with large datasets."""
    print("\n=== Performance with Large Datasets ===")
    
    # Create large set of distributions
    np.random.seed(42)
    n_distributions = 1000
    n_features = 50
    
    # Generate random distributions (using Dirichlet distribution)
    alpha = np.ones(n_features)
    large_distributions = np.random.dirichlet(alpha, size=n_distributions)
    
    print(f"Generated {n_distributions} distributions with {n_features} features each")
    print(f"Dataset shape: {large_distributions.shape}")
    print(f"Memory usage: ~{large_distributions.nbytes / 1024 / 1024:.2f} MB")
    
    # Point-to-array computation
    reference_dist = large_distributions[0]
    print(f"\nComputing KL from 1 reference to {n_distributions} distributions...")
    start_time = time.time()
    kl_values = kullback_leibler_divergence(reference_dist, large_distributions)
    end_time = time.time()
    
    print(f"Computed in {end_time - start_time:.4f} seconds")
    print(f"Min KL: {np.min(kl_values):.6f}, Max KL: {np.max(kl_values):.6f}")
    print(f"Mean KL: {np.mean(kl_values):.6f}, Median KL: {np.median(kl_values):.6f}")
    
    # Pairwise computation (smaller subset due to O(n^2) complexity)
    n_subset = 100
    subset = large_distributions[:n_subset]
    
    print(f"\nComputing pairwise KL divergences for {n_subset} distributions...")
    print(f"Result will be {n_subset}x{n_subset} = {n_subset**2} values")
    
    start_time = time.time()
    kl_matrix = kullback_leibler_divergence(subset)
    end_time = time.time()
    
    print(f"Computed in {end_time - start_time:.4f} seconds")
    print(f"Matrix shape: {kl_matrix.shape}")
    print(f"Matrix memory: ~{kl_matrix.nbytes / 1024 / 1024:.2f} MB")
    
    # Verify asymmetry
    asymmetry = np.abs(kl_matrix - kl_matrix.T)
    print("\nAsymmetry verification:")
    print(f"  Max |KL(i||j) - KL(j||i)|: {np.max(asymmetry):.6f}")
    print(f"  Mean asymmetry: {np.mean(asymmetry):.6f}")


def example_validation():
    """Example showing distribution validation."""
    print("\n=== Distribution Validation ===")
    
    print("Valid distributions:")
    valid_dists = [
        ([0.5, 0.5], "Uniform binary"),
        ([0.7, 0.2, 0.1], "Skewed"),
        ([0.25, 0.25, 0.25, 0.25], "Uniform 4-way"),
    ]
    
    for dist, desc in valid_dists:
        is_valid = validate_distribution(dist)
        print(f"  {desc:20s} {dist} -> Valid: {is_valid}")
    
    print("\nInvalid distributions:")
    invalid_dists = [
        ([0.5, 0.6], "Sum > 1"),
        ([0.3, 0.3], "Sum < 1"),
        ([-0.1, 1.1], "Negative value"),
        ([0.0, 0.0], "All zeros"),
    ]
    
    for dist, desc in invalid_dists:
        is_valid = validate_distribution(dist)
        print(f"  {desc:20s} {dist} -> Valid: {is_valid}")
        
        # Show how to fix with normalization. Rescaling needs mass to rescale:
        # given an all-zero vector, normalize_distribution warns and substitutes
        # the uniform distribution, which is a guess rather than a fix.
        values = np.array(dist)
        if not is_valid and np.all(values >= 0):
            if values.sum() > 0:
                print(f"    -> Fixed by normalization: {normalize_distribution(dist)}")
            else:
                print("    -> Cannot fix: there is no mass to rescale")


def example_real_world_text():
    """Example: Text analysis with word distributions."""
    print("\n=== Real-World Example: Text Analysis ===")
    
    # Word frequency distributions from different documents
    # Vocabulary: ['the', 'a', 'is', 'to', 'of', 'and', 'in', 'that', 'it', 'for']
    
    documents = {
        "Scientific Paper": [120, 80, 45, 90, 85, 70, 60, 50, 40, 55],
        "News Article": [150, 90, 50, 80, 70, 100, 65, 45, 50, 60],
        "Novel": [100, 110, 40, 95, 60, 90, 55, 70, 85, 65],
        "Technical Manual": [80, 60, 55, 100, 50, 50, 70, 40, 45, 55],
    }
    
    print("Analyzing word distributions across different document types...")
    print("\nRaw word counts:")
    for doc_type, counts in documents.items():
        print(f"  {doc_type:20s}: total words = {sum(counts)}")
    
    # Normalize to probability distributions
    distributions = {}
    for doc_type, counts in documents.items():
        distributions[doc_type] = normalize_distribution(counts)
    
    print("\nComputing pairwise KL divergences...")
    doc_types = list(distributions.keys())
    dist_array = np.array([distributions[dt] for dt in doc_types])
    kl_matrix = kullback_leibler_divergence(dist_array)
    
    # Display as table
    print(f"\n{'':>20}", " ".join(f"{dt[:10]:>10}" for dt in doc_types))
    for i, dt1 in enumerate(doc_types):
        row_str = " ".join(f"{kl_matrix[i, j]:>10.4f}" for j in range(len(doc_types)))
        print(f"{dt1:>20} {row_str}")
    
    # Find most similar pairs
    print("\nMost similar document types (excluding diagonal):")
    similarities = []
    for i in range(len(doc_types)):
        for j in range(i+1, len(doc_types)):
            avg_kl = (kl_matrix[i, j] + kl_matrix[j, i]) / 2
            similarities.append((doc_types[i], doc_types[j], avg_kl))
    
    similarities.sort(key=lambda x: x[2])
    for dt1, dt2, kl in similarities[:3]:
        print(f"  {dt1} <-> {dt2}: Avg KL = {kl:.4f}")


def example_real_world_recommendations():
    """Example: Recommendation system with user preference distributions."""
    print("\n=== Real-World Example: Recommendation System ===")
    
    # User preference distributions over movie genres
    # Genres: Action, Comedy, Drama, Horror, Romance, Sci-Fi
    user_profiles = {
        "Alice": [0.30, 0.10, 0.30, 0.05, 0.15, 0.10],
        "Bob": [0.35, 0.25, 0.15, 0.05, 0.10, 0.10],
        "Carol": [0.10, 0.15, 0.35, 0.10, 0.25, 0.05],
        "Dave": [0.40, 0.20, 0.10, 0.10, 0.05, 0.15],
    }
    
    print("User preference distributions over genres:")
    print("[Action, Comedy, Drama, Horror, Romance, Sci-Fi]")
    for user, prefs in user_profiles.items():
        print(f"  {user:8s}: {prefs}")
    
    # New user with incomplete data
    new_user_ratings = [25, 5, 15, 2, 8, 5]  # Raw counts
    new_user_dist = normalize_distribution(new_user_ratings)
    
    print(f"\nNew user ratings (raw): {new_user_ratings}")
    print(f"Normalized distribution: {new_user_dist}")
    
    # Find most similar existing user
    print("\nFinding similar users for recommendations...")
    user_names = list(user_profiles.keys())
    user_dists = np.array([user_profiles[name] for name in user_names])
    
    kl_to_users = kullback_leibler_divergence(new_user_dist, user_dists)
    
    print("\nKL divergence to each user:")
    for name, kl in zip(user_names, kl_to_users):
        print(f"  {name:8s}: KL = {kl:.6f}")
    
    most_similar_idx = np.argmin(kl_to_users)
    most_similar_user = user_names[most_similar_idx]
    
    print(f"\nMost similar user: {most_similar_user}")
    print(f"Recommendation: Show movies that {most_similar_user} liked!")


def example_edge_cases():
    """Example demonstrating edge cases and special scenarios."""
    print("\n=== Edge Cases and Special Scenarios ===")
    
    # Case 1: Identical distributions
    print("1. Identical distributions (KL = 0):")
    p = np.array([0.4, 0.3, 0.3])
    kl = kullback_leibler_divergence(p, p)
    print(f"   P = Q = {p}")
    print(f"   KL(P||P) = {kl:.10f} (should be 0)")
    
    # Case 2: Very peaked vs uniform
    print("\n2. Very peaked vs uniform:")
    peaked = np.array([0.98, 0.01, 0.01])
    uniform = np.array([0.33333333, 0.33333333, 0.33333334])
    kl_peaked_to_uniform = kullback_leibler_divergence(peaked, uniform)
    kl_uniform_to_peaked = kullback_leibler_divergence(uniform, peaked)
    print(f"   Peaked:  {peaked}")
    print(f"   Uniform: {uniform}")
    print(f"   KL(Peaked||Uniform) = {kl_peaked_to_uniform:.6f}")
    print(f"   KL(Uniform||Peaked) = {kl_uniform_to_peaked:.6f}")
    print("   Notice the large asymmetry!")
    
    # Case 3: Binary distributions
    print("\n3. Binary distributions (coin flips):")
    fair_coin = np.array([0.5, 0.5])
    biased_coin = np.array([0.7, 0.3])
    kl = kullback_leibler_divergence(fair_coin, biased_coin)
    print(f"   Fair coin:   {fair_coin}")
    print(f"   Biased coin: {biased_coin}")
    print(f"   KL(Fair||Biased) = {kl:.6f}")
    
    # Case 4: Sparse distributions
    print("\n4. Sparse distributions:")
    sparse1 = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    sparse2 = np.array([0.0, 0.5, 0.5, 0.0, 0.0])
    sparse3 = np.array([0.4, 0.4, 0.2, 0.0, 0.0])
    
    print(f"   Sparse1: {sparse1}")
    print(f"   Sparse2: {sparse2}")
    print(f"   Sparse3: {sparse3}")
    
    kl_12 = kullback_leibler_divergence(sparse1, sparse2)
    kl_13 = kullback_leibler_divergence(sparse1, sparse3)
    
    print(f"   KL(Sparse1||Sparse2) = {kl_12:.6f}")
    print(f"   KL(Sparse1||Sparse3) = {kl_13:.6f}")


def example_using_registry():
    """Example using the distmeasures registry."""
    print("\n=== Using the distmeasures Registry ===")
    
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.4, 0.4, 0.2])
    
    print("Computing KL divergence via registry:")
    print(f"P = {p}")
    print(f"Q = {q}")
    
    # Method 1: Using get_distance with metric name
    kl1 = get_distance("kullback_leibler", p, q)
    print("\nMethod 1 - get_distance('kullback_leibler'):")
    print(f"  Result: {kl1:.6f}")
    
    # Method 2: Using alias
    kl2 = get_distance("kullback_leibler", p, q)
    print("\nMethod 2 - get_distance('kullback_leibler'):")
    print(f"  Result: {kl2:.6f}")
    
    # Method 3: Direct function import
    from distmeasures.distribution import kullback_leibler_divergence
    kl3 = kullback_leibler_divergence(p, q)
    print("\nMethod 3 - Direct import:")
    print(f"  Result: {kl3:.6f}")
    
    print(f"\nAll methods give same result: {kl1 == kl2 == kl3}")


if __name__ == "__main__":
    example_basic_usage()
    example_normalization()
    example_zero_handling()
    example_point_to_array()
    example_pairwise_computation()
    example_model_selection()
    example_information_theory()
    example_axis_operations()
    example_performance()
    example_validation()
    example_real_world_text()
    example_real_world_recommendations()
    example_edge_cases()
    example_using_registry()
    
    print("\n" + "="*60)
    print("All examples completed successfully!")
    print("="*60)