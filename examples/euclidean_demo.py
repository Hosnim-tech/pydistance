# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Integration example showing how to use the numeric family of distmeasures: Euclidean Distance"""

import numpy as np
import time
from distmeasures import get_distance, prepare_data
from distmeasures.numeric import euclidean_distance


def example_pure_numpy_usage():
    """Example of using euclidean distance with pure NumPy arrays."""
    print("=== Pure NumPy Usage ===")
    
    # Point-to-point distance
    point1 = np.array([1, 2])
    point2 = np.array([3, 4])
    distance = euclidean_distance(point1, point2)
    print(f"Euclidean distance between {point1} and {point2}: {distance:.3f}")
    
    # Point-to-array distance
    point = np.array([0, 0])
    points_array = np.array([[1, 0], [0, 1], [1, 1], [3, 4]])
    distances = euclidean_distance(point, points_array)
    print(f"Distances from {point} to array: {distances}")
    
    # Pairwise distances
    pairwise_matrix = euclidean_distance(points_array)
    print(f"Pairwise distance matrix:\n{pairwise_matrix}")


def example_with_file_io():
    """Example of using euclidean distance with file I/O."""
    print("\n=== File I/O Integration ===")
    
    # Create sample data files (in practice, these would exist)
    sample_points = np.array([[0, 0], [3, 4], [0, 1]])
    sample_matrix = np.array([[1, 2, 3], [4, 5, 6]])
    
    # Simulate file loading using prepare_data
    # In practice, you would pass file paths to prepare_data
    print("Loading data using prepare_data...")
    x_data, y_data = prepare_data(sample_points, sample_matrix)
    
    print(f"Loaded x_data shape: {x_data.shape}")
    print(f"Loaded y_data shape: {y_data.shape}")
    
    # Now compute distances on the loaded data
    try:
        # This would fail due to incompatible shapes, but shows the pattern
        distances = euclidean_distance(x_data, y_data)
        print(f"Computed distances: {distances}")
    except ValueError as e:
        print(f"Expected error due to shape mismatch: {e}")
        
        # Compute pairwise distances on x_data instead
        pairwise_dist = euclidean_distance(x_data)
        print(f"Pairwise distances on loaded data:\n{pairwise_dist}")


def example_axis_operations():
    """Example of axis-specific euclidean distance computations."""
    print("\n=== Axis Operations ===")
    
    # Create sample matrices
    X = np.array([[1, 2, 3], [4, 5, 6]])  # 2x3 matrix
    Y = np.array([[7, 8, 9], [10, 11, 12]])  # 2x3 matrix
    
    print(f"Matrix X:\n{X}")
    print(f"Matrix Y:\n{Y}")
    
    # Row-wise distances (axis=0, default)
    row_distances = get_distance("euclidean", X, Y, axis=0)
    print(f"Row-wise distances (axis=0): {row_distances}")
    
    # Column-wise distances (axis=1)
    col_distances = get_distance("euclidean", X, Y, axis=1)
    print(f"Column-wise distances (axis=1): {col_distances}")
    
    # Pairwise column distances
    col_pairwise = get_distance("euclidean", X, axis=1)
    print(f"Pairwise column distances:\n{col_pairwise}")


def example_performance_optimized():
    """Example showing performance-optimized euclidean distance operations."""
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
    start_time = time.time()
    distances = euclidean_distance(single_point, large_array)
    end_time = time.time()
    
    print(f"Computed {distances.shape[0]} distances in {end_time - start_time:.4f} seconds")
    print(f"Min distance: {np.min(distances):.4f}, Max distance: {np.max(distances):.4f}")
    
    # Efficient pairwise computation (smaller array for demo)
    smaller_array = np.random.rand(100, 10)
    start_time = time.time()
    pairwise_distances = euclidean_distance(smaller_array)
    end_time = time.time()
    
    print(f"Computed {pairwise_distances.shape[0]}x{pairwise_distances.shape[1]} pairwise matrix in {end_time - start_time:.4f} seconds")


def example_error_handling():
    """Example of proper error handling."""
    print("\n=== Error Handling ===")
    
    # Dimension mismatch
    try:
        euclidean_distance([1, 2], [1, 2, 3])
    except ValueError as e:
        print(f"Dimension mismatch error: {e}")
    
    # Invalid input type
    try:
        euclidean_distance({"not": "valid"})
    except TypeError as e:
        print(f"Invalid input type error: {e}")
    
    # Axis mismatch
    try:
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        euclidean_distance(X, Y, axis=1)
    except ValueError as e:
        print(f"Axis dimension error: {e}")


def example_geometric_properties():
    """Example of geometric properties specific to Euclidean distance."""
    print("\n=== Geometric Properties ===")
    
    # Distance symmetry
    point_a = np.array([1, 2])
    point_b = np.array([4, 6])
    dist_ab = euclidean_distance(point_a, point_b)
    dist_ba = euclidean_distance(point_b, point_a)
    print("Distance symmetry:")
    print(f"  A to B: {dist_ab:.6f}")
    print(f"  B to A: {dist_ba:.6f}")
    print(f"  Are equal: {np.isclose(dist_ab, dist_ba)}")
    
    # Triangle inequality
    point_c = np.array([2, 3])
    dist_ac = euclidean_distance(point_a, point_c)
    dist_bc = euclidean_distance(point_b, point_c)
    print("\nTriangle inequality (d(A,B) <= d(A,C) + d(C,B)):")
    print(f"  d(A,B): {dist_ab:.3f}")
    print(f"  d(A,C): {dist_ac:.3f}")
    print(f"  d(C,B): {dist_bc:.3f}")
    print(f"  d(A,C) + d(C,B): {dist_ac + dist_bc:.3f}")
    print(f"  Inequality holds: {dist_ab <= dist_ac + dist_bc}")
    
    # Identity property (distance to self = 0)
    self_distance = euclidean_distance(point_a, point_a)
    print("\nIdentity property:")
    print(f"  Distance to self: {self_distance}")
    
    # Pythagorean theorem verification
    origin = np.array([0, 0])
    right_triangle_point = np.array([3, 4])
    hypotenuse = euclidean_distance(origin, right_triangle_point)
    expected = np.sqrt(3**2 + 4**2)
    print("\nPythagorean theorem (3-4-5 triangle):")
    print(f"  Computed distance: {hypotenuse:.6f}")
    print(f"  Expected (sqrt(3^2 + 4^2)): {expected:.6f}")
    print(f"  Difference: {abs(hypotenuse - expected):.10f}")


def example_real_world_scenario():
    """Example of real-world clustering and nearest neighbor scenarios."""
    print("\n=== Real-World Clustering Example ===")
    
    # Simulate customer data: [age, income_k, spending_score]
    customers = {
        "Young Low Earner": [25, 30, 40],
        "Young High Earner": [28, 80, 85],
        "Middle Low Earner": [45, 35, 30],
        "Middle High Earner": [42, 90, 75],
        "Senior Low Earner": [65, 25, 20],
        "Senior High Earner": [68, 70, 60],
    }
    
    customer_names = list(customers.keys())
    customer_vectors = np.array(list(customers.values()))
    
    print("Customer profiles [age, income_k, spending_score]:")
    for name, profile in customers.items():
        print(f"  {name:>18}: {profile}")
    
    # New customer to classify
    new_customer = [35, 60, 65]  # Middle-aged, good income, high spending
    print(f"\nNew customer profile: {new_customer}")
    
    # Find nearest neighbors
    distances = euclidean_distance(new_customer, customer_vectors)
    nearest_indices = np.argsort(distances)
    
    print("\nNearest neighbors (by Euclidean distance):")
    for i, idx in enumerate(nearest_indices[:3]):
        print(f"  {i+1}. {customer_names[idx]:>18}: distance = {distances[idx]:.2f}")
    
    # Cluster analysis - compute all pairwise distances
    pairwise_distances = euclidean_distance(customer_vectors)
    print("\nCustomer similarity matrix (smaller = more similar):")
    
    # Print header
    print(f"{'':>18}", " ".join(f"{name[:8]:>8}" for name in customer_names))
    
    # Print matrix
    for i, name in enumerate(customer_names):
        row_str = " ".join(f"{pairwise_distances[i, j]:>8.1f}" for j in range(len(customer_names)))
        print(f"{name[:18]:>18} {row_str}")


def example_high_dimensional_data():
    """Example with high-dimensional data (common in ML)."""
    print("\n=== High-Dimensional Data Example ===")
    
    # Simulate feature vectors (e.g., image features, word embeddings)
    np.random.seed(42)  # For reproducible results
    
    # Create some structured high-dimensional data
    n_samples = 8
    n_features = 100
    
    # Create clusters in high-dimensional space
    cluster1 = np.random.normal(0, 1, (n_samples//2, n_features))  # Centered at origin
    cluster2 = np.random.normal(5, 1, (n_samples//2, n_features))  # Shifted cluster
    
    data = np.vstack([cluster1, cluster2])
    labels = ["Cluster1"] * (n_samples//2) + ["Cluster2"] * (n_samples//2)
    
    print(f"High-dimensional data shape: {data.shape}")
    print(f"Features per sample: {n_features}")
    
    # Compute pairwise distances
    start_time = time.time()
    pairwise_dists = euclidean_distance(data)
    end_time = time.time()
    
    print(f"Computed {n_samples}x{n_samples} distance matrix in {end_time - start_time:.4f} seconds")
    
    # Analyze within-cluster vs between-cluster distances
    within_cluster1 = []
    within_cluster2 = []
    between_clusters = []
    
    for i in range(n_samples):
        for j in range(i+1, n_samples):
            dist = pairwise_dists[i, j]
            if labels[i] == labels[j] == "Cluster1":
                within_cluster1.append(dist)
            elif labels[i] == labels[j] == "Cluster2":
                within_cluster2.append(dist)
            else:
                between_clusters.append(dist)
    
    print("\nCluster analysis:")
    print(f"  Within Cluster1 - Mean: {np.mean(within_cluster1):.2f}, Std: {np.std(within_cluster1):.2f}")
    print(f"  Within Cluster2 - Mean: {np.mean(within_cluster2):.2f}, Std: {np.std(within_cluster2):.2f}")
    print(f"  Between Clusters - Mean: {np.mean(between_clusters):.2f}, Std: {np.std(between_clusters):.2f}")
    
    # Verify clusters are well-separated
    separation_ratio = np.mean(between_clusters) / max(np.mean(within_cluster1), np.mean(within_cluster2))
    print(f"  Separation ratio: {separation_ratio:.2f} (>1.0 indicates good separation)")


def example_practical_applications():
    """Example showing practical applications of Euclidean distance."""
    print("\n=== Practical Applications ===")
    
    print("1. GPS Navigation (2D coordinates)")
    # Simulate GPS coordinates (latitude, longitude scaled)
    locations = {
        "Home": [40.7589, -73.9851],      # NYC coordinates (scaled)
        "Work": [40.7614, -73.9776],      # Close to home
        "Gym": [40.7505, -73.9934],       # A bit further
        "Restaurant": [40.7282, -74.0776], # Much further
    }
    
    home = locations["Home"]
    for name, coords in locations.items():
        if name != "Home":
            dist = euclidean_distance(home, coords)
            # Convert to approximate meters (rough approximation)
            meters = dist * 111000  # Very rough conversion
            print(f"  Distance from Home to {name}: {dist:.4f} degrees ~ {meters:.0f}m")
    
    print("\n2. Color Similarity (RGB space)")
    # RGB color vectors
    colors = {
        "Red": [255, 0, 0],
        "Green": [0, 255, 0],
        "Blue": [0, 0, 255],
        "Yellow": [255, 255, 0],
        "Purple": [128, 0, 128],
        "Orange": [255, 165, 0],
    }
    
    reference_color = colors["Red"]
    print(f"  Color similarity to Red {reference_color}:")
    for name, rgb in colors.items():
        if name != "Red":
            dist = euclidean_distance(reference_color, rgb)
            similarity = 1 / (1 + dist/100)  # Normalize to 0-1
            print(f"    {name:>8}: distance = {dist:.1f}, similarity = {similarity:.3f}")
    
    print("\n3. Recommendation System (User Preferences)")
    # User rating vectors [Action, Comedy, Drama, Horror, Romance]
    user_ratings = {
        "Alice": [5, 2, 4, 1, 3],
        "Bob": [4, 5, 2, 1, 2],
        "Carol": [2, 3, 5, 2, 4],
        "Dave": [5, 3, 3, 4, 2],
    }
    
    new_user = [4, 1, 3, 2, 1]  # Likes action and drama, not comedy
    print(f"  New user preferences: {new_user}")
    print("  Most similar users:")
    
    similarities = []
    for name, ratings in user_ratings.items():
        dist = euclidean_distance(new_user, ratings)
        similarity = 1 / (1 + dist)  # Convert distance to similarity
        similarities.append((name, dist, similarity))
    
    # Sort by similarity (highest first)
    similarities.sort(key=lambda x: x[2], reverse=True)
    
    for name, dist, sim in similarities:
        print(f"    {name:>5}: distance = {dist:.2f}, similarity = {sim:.3f}")


if __name__ == "__main__":
    example_pure_numpy_usage()
    example_with_file_io()
    example_axis_operations()
    example_performance_optimized()
    example_error_handling()
    example_geometric_properties()
    example_real_world_scenario()
    example_high_dimensional_data()
    example_practical_applications()