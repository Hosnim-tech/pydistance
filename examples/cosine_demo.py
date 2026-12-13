# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Integration example showing how to use the angular family of distmeasures: Cosine Similarity"""

import numpy as np
from distmeasures import get_distance, prepare_data
from distmeasures.angular import cosine_similarity


def example_pure_numpy_usage():
    """Example of using cosine similarity with pure NumPy arrays."""
    print("=== Pure NumPy Usage ===")
    
    # Point-to-point similarity
    point1 = np.array([1, 0])
    point2 = np.array([0, 1])
    similarity = cosine_similarity(point1, point2)
    print(f"Cosine similarity between {point1} and {point2}: {similarity}")
    
    # Point-to-array similarity
    point = np.array([1, 0])
    points_array = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]])
    similarities = cosine_similarity(point, points_array)
    print(f"Similarities from {point} to array: {similarities}")
    
    # Pairwise similarities
    pairwise_matrix = cosine_similarity(points_array)
    print(f"Pairwise similarity matrix:\n{pairwise_matrix}")


def example_with_file_io():
    """Example of using cosine similarity with file I/O."""
    print("\n=== File I/O Integration ===")
    
    # Create sample data files (in practice, these would exist)
    sample_vectors = np.array([[1, 0], [0, 1], [1, 1]])
    sample_matrix = np.array([[1, 2, 3], [4, 5, 6]])
    
    # Simulate file loading using prepare_data
    # In practice, you would pass file paths to prepare_data
    print("Loading data using prepare_data...")
    x_data, y_data = prepare_data(sample_vectors, sample_matrix)
    
    print(f"Loaded x_data shape: {x_data.shape}")
    print(f"Loaded y_data shape: {y_data.shape}")
    
    # Now compute similarities on the loaded data
    try:
        # This would fail due to incompatible shapes, but shows the pattern
        similarities = cosine_similarity(x_data, y_data)
        print(f"Computed similarities: {similarities}")
    except ValueError as e:
        print(f"Expected error due to shape mismatch: {e}")
        
        # Compute pairwise similarities on x_data instead
        pairwise_sim = cosine_similarity(x_data)
        print(f"Pairwise similarities on loaded data:\n{pairwise_sim}")


def example_axis_operations():
    """Example of axis-specific cosine similarity computations."""
    print("\n=== Axis Operations ===")
    
    # Create sample matrices
    X = np.array([[1, 2, 3], [4, 5, 6]])  # 2x3 matrix
    Y = np.array([[7, 8, 9], [1, 1, 1]])  # 2x3 matrix
    
    print(f"Matrix X:\n{X}")
    print(f"Matrix Y:\n{Y}")
    
    # Row-wise similarities (axis=0, default)
    row_similarities = get_distance("cosine", X, Y, axis=0)
    print(f"Row-wise similarities (axis=0): {row_similarities}")
    
    # Column-wise similarities (axis=1)
    col_similarities = get_distance("cosine", X, Y, axis=1)
    print(f"Column-wise similarities (axis=1): {col_similarities}")
    
    # Pairwise column similarities
    col_pairwise = get_distance("cosine", X, axis=1)
    print(f"Pairwise column similarities:\n{col_pairwise}")


def example_performance_optimized():
    """Example showing performance-optimized cosine similarity operations."""
    print("\n=== Performance Optimization ===")

    # For reproducible results: without this the figures below differ on
    # every run, which the analysis sections of these demos already avoid.
    np.random.seed(42)
    
    # Large arrays for performance testing
    large_array = np.random.rand(1000, 50)
    single_point = np.random.rand(50)
    
    print(f"Large array shape: {large_array.shape}")
    print(f"Single point shape: {single_point.shape}")
    
    # Efficient point-to-array computation using vectorization
    import time
    start_time = time.time()
    similarities = cosine_similarity(single_point, large_array)
    end_time = time.time()
    
    print(f"Computed {similarities.shape[0]} similarities in {end_time - start_time:.4f} seconds")
    print(f"Min similarity: {np.min(similarities):.4f}, Max similarity: {np.max(similarities):.4f}")
    
    # Efficient pairwise computation (smaller array for demo)
    smaller_array = np.random.rand(100, 10)
    start_time = time.time()
    pairwise_similarities = cosine_similarity(smaller_array)
    end_time = time.time()
    
    print(f"Computed {pairwise_similarities.shape[0]}x{pairwise_similarities.shape[1]} pairwise matrix in {end_time - start_time:.4f} seconds")


def example_error_handling():
    """Example of proper error handling."""
    print("\n=== Error Handling ===")
    
    # Dimension mismatch
    try:
        cosine_similarity([1, 2], [1, 2, 3])
    except ValueError as e:
        print(f"Dimension mismatch error: {e}")
    
    # Invalid input type
    try:
        cosine_similarity({"not": "valid"})
    except TypeError as e:
        print(f"Invalid input type error: {e}")
    
    # Axis mismatch
    try:
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        cosine_similarity(X, Y, axis=1)
    except ValueError as e:
        print(f"Axis dimension error: {e}")


def example_special_cases():
    """Example of special cases specific to cosine similarity."""
    print("\n=== Special Cases ===")
    
    # Zero vector handling
    zero_vec = np.array([0, 0])
    normal_vec = np.array([1, 1])
    similarity = cosine_similarity(zero_vec, normal_vec)
    print(f"Zero vector vs normal vector: {similarity} (a zero vector has no direction: undefined)")
    
    # Magnitude invariance
    small_vec = np.array([1, 1])
    large_vec = np.array([1000, 1000])
    tiny_vec = np.array([0.001, 0.001])
    
    print("Magnitude invariance test:")
    print(f"  small_vec vs large_vec: {cosine_similarity(small_vec, large_vec):.6f}")
    print(f"  small_vec vs tiny_vec:  {cosine_similarity(small_vec, tiny_vec):.6f}")
    print("  (All should be 1.0 - same direction)")
    
    # Perfect correlations
    perfect_pos = cosine_similarity([3, 4], [6, 8])  # Same direction
    perfect_neg = cosine_similarity([3, 4], [-3, -4])  # Opposite direction
    orthogonal = cosine_similarity([1, 0], [0, 1])  # Perpendicular
    
    print(f"Perfect positive correlation: {perfect_pos}")
    print(f"Perfect negative correlation: {perfect_neg}")
    print(f"Orthogonal vectors: {orthogonal}")


def example_real_world_scenario():
    """Example of a real-world text similarity scenario."""
    print("\n=== Real-World Text Similarity ===")
    
    # Simulate document TF-IDF vectors
    # Features: ["python", "machine", "learning", "data", "web", "api"]
    documents = {
        "ML Paper": [0.8, 0.9, 0.9, 0.8, 0.0, 0.1],
        "Web Tutorial": [0.7, 0.0, 0.1, 0.2, 0.9, 0.8],
        "Data Science": [0.6, 0.7, 0.8, 0.9, 0.1, 0.2],
        "API Guide": [0.9, 0.1, 0.0, 0.1, 0.6, 0.9],
        "Mixed Content": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    }
    
    doc_names = list(documents.keys())
    doc_vectors = np.array(list(documents.values()))
    
    print("Document vectors (TF-IDF features):")
    features = ["python", "machine", "learning", "data", "web", "api"]
    print(f"{'Document':>12}: {features}")
    for name, vector in documents.items():
        print(f"{name:>12}: {[f'{x:.1f}' for x in vector]}")
    
    # Compute document similarities
    query_doc = "ML Paper"
    query_vector = documents[query_doc]
    other_vectors = [documents[name] for name in doc_names if name != query_doc]
    other_names = [name for name in doc_names if name != query_doc]
    
    similarities = cosine_similarity(query_vector, other_vectors)
    
    print(f"\nSimilarity of '{query_doc}' to other documents:")
    for name, sim in zip(other_names, similarities):
        similarity_desc = "Very High" if sim > 0.8 else "High" if sim > 0.6 else "Medium" if sim > 0.4 else "Low"
        print(f"  vs {name:>12}: {sim:.3f} ({similarity_desc})")
    
    # Full pairwise similarity matrix
    pairwise_sims = cosine_similarity(doc_vectors)
    print("\nFull pairwise document similarity matrix:")
    print(f"{'':>12}", " ".join(f"{name[:8]:>8}" for name in doc_names))
    for i, name in enumerate(doc_names):
        row_str = " ".join(f"{pairwise_sims[i, j]:>8.3f}" for j in range(len(doc_names)))
        print(f"{name[:12]:>12} {row_str}")


if __name__ == "__main__":
    example_pure_numpy_usage()
    example_with_file_io()
    example_axis_operations()
    example_performance_optimized()
    example_error_handling()
    example_special_cases()
    example_real_world_scenario()