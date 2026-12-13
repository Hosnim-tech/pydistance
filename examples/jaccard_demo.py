# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Integration example showing how to use the binary family of distmeasures: Jaccard Similarity"""

import numpy as np
from distmeasures import get_distance, prepare_data
from distmeasures.binary import jaccard_similarity


def example_pure_numpy_usage():
    """Example of using Jaccard similarity with pure NumPy arrays."""
    print("=== Pure NumPy Usage ===")
    
    # Point-to-point similarity
    user1 = np.array([1, 0, 1, 1, 0])  # Bought items 0, 2, 3
    user2 = np.array([1, 1, 0, 1, 0])  # Bought items 0, 1, 3
    similarity = jaccard_similarity(user1, user2)
    print(f"Jaccard similarity between users: {similarity:.3f}")
    print(f"  User1 purchases: {user1} (items: {np.where(user1)[0]})")
    print(f"  User2 purchases: {user2} (items: {np.where(user2)[0]})")
    
    # Point-to-array similarity (one user vs multiple users)
    user_query = np.array([1, 0, 1, 0, 1])
    user_database = np.array([
        [1, 1, 1, 0, 0],  # User A
        [0, 0, 1, 1, 1],  # User B
        [1, 0, 0, 0, 1],  # User C
        [1, 1, 1, 1, 1]   # User D (bought everything)
    ])
    similarities = jaccard_similarity(user_query, user_database)
    print(f"\nQuery user vs database similarities: {similarities}")
    
    # Pairwise similarities
    pairwise_matrix = jaccard_similarity(user_database)
    print(f"\nPairwise user similarity matrix:\n{pairwise_matrix}")


def example_with_file_io():
    """Example of using Jaccard similarity with file I/O."""
    print("\n=== File I/O Integration ===")
    
    # Create sample binary data (e.g., gene expression, market basket data)
    sample_binary_data = np.array([
        [1, 0, 1, 0, 1],
        [0, 1, 1, 1, 0],
        [1, 1, 0, 0, 1]
    ])
    sample_features = np.array([
        [1, 1, 0, 1, 0],
        [0, 1, 1, 0, 1]
    ])
    
    # Simulate file loading using prepare_data
    print("Loading binary data using prepare_data...")
    x_data, y_data = prepare_data(sample_binary_data, sample_features)
    
    print(f"Loaded x_data shape: {x_data.shape}")
    print(f"Loaded y_data shape: {y_data.shape}")
    
    # Compute similarities on loaded data
    try:
        # This would fail due to incompatible shapes, but shows the pattern
        similarities = jaccard_similarity(x_data, y_data)
        print(f"Computed similarities: {similarities}")
    except ValueError as e:
        print(f"Expected error due to shape mismatch: {e}")
        
        # Compute pairwise similarities on x_data instead
        pairwise_sim = jaccard_similarity(x_data)
        print(f"Pairwise similarities on loaded data:\n{pairwise_sim}")


def example_axis_operations():
    """Example of axis-specific Jaccard similarity computations."""
    print("\n=== Axis Operations ===")
    
    # Create sample binary matrices (e.g., document-term matrices)
    X = np.array([
        [1, 1, 0, 1, 0],  # Document 1: words 0,1,3
        [0, 1, 1, 0, 1]   # Document 2: words 1,2,4
    ])
    
    Y = np.array([
        [1, 0, 1, 1, 0],  # Document 3: words 0,2,3
        [1, 1, 1, 0, 0]   # Document 4: words 0,1,2
    ])
    
    print(f"Document-term matrix X:\n{X}")
    print(f"Document-term matrix Y:\n{Y}")
    
    # Row-wise similarities (document vs document, axis=0, default)
    row_similarities = get_distance("jaccard", X, Y, axis=0)
    print(f"Document-wise similarities (axis=0): {row_similarities}")
    
    # Column-wise similarities (term vs term, axis=1)
    col_similarities = get_distance("jaccard", X, Y, axis=1)
    print(f"Term-wise similarities (axis=1): {col_similarities}")
    
    # Pairwise document similarities within X
    doc_pairwise = get_distance("jaccard", X, axis=0)
    print(f"Pairwise document similarities in X:\n{doc_pairwise}")


def example_performance_optimized():
    """Example showing performance-optimized Jaccard similarity operations."""
    print("\n=== Performance Optimization ===")

    # For reproducible results: without this the figures below differ on
    # every run, which the analysis sections of these demos already avoid.
    np.random.seed(42)
    
    # Large sparse binary arrays (e.g., large-scale recommendation systems)
    large_binary_array = np.random.choice([0, 1], size=(1000, 100), p=[0.9, 0.1])  # 10% sparsity
    single_user = np.random.choice([0, 1], size=100, p=[0.9, 0.1])
    
    print(f"Large binary array shape: {large_binary_array.shape}")
    print(f"Single user vector shape: {single_user.shape}")
    print(f"Sparsity: {(1 - np.mean(large_binary_array))*100:.1f}% zeros")
    
    # Efficient point-to-array computation
    import time
    start_time = time.time()
    similarities = jaccard_similarity(single_user, large_binary_array)
    end_time = time.time()
    
    print(f"Computed {similarities.shape[0]} similarities in {end_time - start_time:.4f} seconds")
    print(f"Non-zero similarities: {np.sum(similarities > 0)} / {len(similarities)}")
    print(f"Max similarity: {np.max(similarities):.4f}, Mean similarity: {np.mean(similarities):.4f}")
    
    # Efficient pairwise computation (smaller array for demo)
    smaller_binary_array = np.random.choice([0, 1], size=(200, 50), p=[0.8, 0.2])
    start_time = time.time()
    pairwise_similarities = jaccard_similarity(smaller_binary_array)
    end_time = time.time()
    
    print(f"Computed {pairwise_similarities.shape[0]}x{pairwise_similarities.shape[1]} pairwise matrix in {end_time - start_time:.4f} seconds")


def example_error_handling():
    """Example of proper error handling."""
    print("\n=== Error Handling ===")
    
    # Dimension mismatch
    try:
        result = jaccard_similarity([1, 0, 1], [1, 0, 1, 1])
    except ValueError as e:
        print(f"Dimension mismatch error: {e}")
    
    # Invalid input type
    try:
        result = jaccard_similarity({"not": "valid"})
    except TypeError as e:
        print(f"Invalid input type error: {e}")
    
    # Non-binary values (should be handled gracefully)
    try:
        result = jaccard_similarity([0.5, 0.7, 0.2], [0.8, 0.1, 0.9])
        print(f"Non-binary values result: {result:.3f} (treated as continuous)")
    except Exception as e:
        print(f"Non-binary values error: {e}")
    
    # Axis mismatch
    try:
        X = np.array([[1, 0], [0, 1]])  # 2x2
        Y = np.array([[1, 0, 1]])       # 1x3
        result = jaccard_similarity(X, Y, axis=1)
    except ValueError as e:
        print(f"Axis dimension error: {e}")


def example_special_cases():
    """Example of special cases specific to Jaccard similarity."""
    print("\n=== Special Cases ===")
    
    # Empty sets (all zeros)
    empty_set1 = np.array([0, 0, 0, 0])
    empty_set2 = np.array([0, 0, 0, 0])
    similarity = jaccard_similarity(empty_set1, empty_set2)
    print(f"Empty sets similarity: {similarity} (0/0, taken as 1.0: the two vectors are identical, as in SciPy)")
    
    # Identical sets
    set1 = np.array([1, 0, 1, 0, 1])
    set2 = np.array([1, 0, 1, 0, 1])
    similarity = jaccard_similarity(set1, set2)
    print(f"Identical sets similarity: {similarity} (should be 1.0)")
    
    # Disjoint sets (no overlap)
    disjoint1 = np.array([1, 1, 0, 0, 0])
    disjoint2 = np.array([0, 0, 1, 1, 1])
    similarity = jaccard_similarity(disjoint1, disjoint2)
    print(f"Disjoint sets similarity: {similarity} (should be 0.0)")
    
    # Subset relationship
    subset = np.array([1, 0, 1, 0, 0])
    superset = np.array([1, 1, 1, 0, 1])
    similarity = jaccard_similarity(subset, superset)
    intersection = np.sum(subset & superset)
    union = np.sum(subset | superset)
    print(f"Subset relationship: {similarity:.3f} = {intersection}/{union}")
    
    # Demonstrate Jaccard vs Simple Matching Coefficient difference
    vec1 = np.array([1, 0, 0, 0, 0])  # Sparse: only 1 positive
    vec2 = np.array([0, 1, 0, 0, 0])  # Sparse: only 1 positive, different position
    jaccard_sim = jaccard_similarity(vec1, vec2)
    
    # SMC would be: (both_0 + both_1) / total = 3/5 = 0.6
    both_0 = np.sum((vec1 == 0) & (vec2 == 0))
    both_1 = np.sum((vec1 == 1) & (vec2 == 1))
    total = len(vec1)
    smc = (both_0 + both_1) / total
    
    print(f"Sparse vectors: Jaccard = {jaccard_sim:.3f}, SMC = {smc:.3f}")
    print("  Jaccard focuses on positive matches, SMC includes negative matches")


def example_market_basket_analysis():
    """Example of market basket analysis - a classic Jaccard application."""
    print("\n=== Market Basket Analysis ===")
    
    # Product categories: [Dairy, Meat, Vegetables, Fruits, Bakery, Beverages]
    customers = {
        "Customer A": [1, 1, 0, 1, 0, 1],  # Dairy, Meat, Fruits, Beverages
        "Customer B": [1, 0, 1, 1, 1, 0],  # Dairy, Vegetables, Fruits, Bakery  
        "Customer C": [0, 1, 1, 0, 0, 1],  # Meat, Vegetables, Beverages
        "Customer D": [1, 1, 1, 1, 1, 1],  # Bought everything
        "Customer E": [0, 0, 0, 0, 1, 1],  # Only Bakery, Beverages
    }
    
    categories = ["Dairy", "Meat", "Vegetables", "Fruits", "Bakery", "Beverages"]
    
    print("Customer purchase patterns:")
    print(f"{'Customer':>12}: {categories}")
    for name, purchases in customers.items():
        purchased_items = [cat for cat, bought in zip(categories, purchases) if bought]
        print(f"{name:>12}: {purchases} -> {purchased_items}")
    
    # Find similar customers for recommendation
    target_customer = "Customer A"
    target_vector = customers[target_customer]
    
    other_customers = {name: vec for name, vec in customers.items() if name != target_customer}
    other_names = list(other_customers.keys())
    other_vectors = list(other_customers.values())
    
    similarities = jaccard_similarity(target_vector, other_vectors)
    
    print(f"\nCustomers similar to {target_customer}:")
    for name, sim in zip(other_names, similarities):
        if sim > 0:
            shared_items = np.sum(np.array(target_vector) & np.array(customers[name]))
            total_items = np.sum(np.array(target_vector) | np.array(customers[name]))
            print(f"  {name:>12}: {sim:.3f} (shared {shared_items}/{total_items} categories)")
        else:
            print(f"  {name:>12}: {sim:.3f} (no shared categories)")
    
    # Full similarity matrix for customer segmentation
    customer_names = list(customers.keys())
    customer_vectors = np.array(list(customers.values()))
    
    similarity_matrix = jaccard_similarity(customer_vectors)
    
    print("\nCustomer similarity matrix:")
    print(f"{'':>12}", " ".join(f"{name[:8]:>8}" for name in customer_names))
    for i, name in enumerate(customer_names):
        row_str = " ".join(f"{similarity_matrix[i, j]:>8.3f}" for j in range(len(customer_names)))
        print(f"{name[:12]:>12} {row_str}")


def example_text_document_similarity():
    """Example of document similarity using binary term vectors."""
    print("\n=== Text Document Similarity ===")
    
    # Documents represented as binary term vectors
    # Terms: ["python", "machine", "learning", "web", "development", "data", "science"]
    documents = {
        "ML Tutorial": [1, 1, 1, 0, 0, 1, 1],       # ML/Data Science focused
        "Web Guide": [1, 0, 0, 1, 1, 0, 0],         # Web development focused
        "Data Analysis": [1, 0, 1, 0, 0, 1, 1],     # Data science focused
        "Full Stack": [1, 0, 0, 1, 1, 1, 0],        # Mixed web + data
        "AI Research": [0, 1, 1, 0, 0, 1, 1],       # AI/ML research focused
    }
    
    terms = ["python", "machine", "learning", "web", "development", "data", "science"]
    
    print("Document term presence (binary vectors):")
    print(f"{'Document':>12}: {terms}")
    for name, vector in documents.items():
        present_terms = [term for term, present in zip(terms, vector) if present]
        print(f"{name:>12}: {vector} -> {present_terms}")
    
    # Find similar documents
    query_doc = "ML Tutorial"
    query_vector = documents[query_doc]
    
    other_docs = {name: vec for name, vec in documents.items() if name != query_doc}
    other_names = list(other_docs.keys())
    other_vectors = list(other_docs.values())
    
    similarities = jaccard_similarity(query_vector, other_vectors)
    
    print(f"\nDocuments similar to '{query_doc}':")
    for name, sim in zip(other_names, similarities):
        shared_terms = np.sum(np.array(query_vector) & np.array(documents[name]))
        total_terms = np.sum(np.array(query_vector) | np.array(documents[name]))
        similarity_desc = "High" if sim > 0.5 else "Medium" if sim > 0.2 else "Low"
        print(f"  {name:>12}: {sim:.3f} ({similarity_desc}) - {shared_terms}/{total_terms} terms")
    
    # Document clustering potential
    doc_names = list(documents.keys())
    doc_vectors = np.array(list(documents.values()))
    pairwise_sims = jaccard_similarity(doc_vectors)
    
    print("\nDocument clustering analysis (similarity > 0.3 suggests same cluster):")
    for i in range(len(doc_names)):
        for j in range(i + 1, len(doc_names)):
            sim = pairwise_sims[i, j]
            if sim > 0.3:
                print(f"  {doc_names[i]} <-> {doc_names[j]}: {sim:.3f} (similar cluster)")


def example_bioinformatics_application():
    """Example of gene expression analysis - another key Jaccard application."""
    print("\n=== Bioinformatics: Gene Expression Analysis ===")
    
    # Binary gene expression patterns (1 = expressed, 0 = not expressed)
    # Genes: ["BRCA1", "TP53", "EGFR", "MYC", "KRAS", "PIK3CA"]
    samples = {
        "Cancer Sample 1": [1, 1, 1, 1, 0, 1],    # High oncogene expression
        "Cancer Sample 2": [1, 1, 0, 1, 1, 0],    # Different cancer profile
        "Normal Sample 1": [0, 1, 0, 0, 0, 0],    # Low expression
        "Normal Sample 2": [0, 1, 1, 0, 0, 0],    # Similar to normal 1
        "Treatment Sample": [1, 1, 0, 0, 0, 1],   # Modified expression
    }
    
    genes = ["BRCA1", "TP53", "EGFR", "MYC", "KRAS", "PIK3CA"]
    
    print("Gene expression patterns (1 = expressed, 0 = not expressed):")
    print(f"{'Sample':>16}: {genes}")
    for name, expression in samples.items():
        expressed_genes = [gene for gene, expr in zip(genes, expression) if expr]
        print(f"{name:>16}: {expression} -> {expressed_genes}")
    
    # Find similar expression profiles
    reference_sample = "Cancer Sample 1"
    reference_vector = samples[reference_sample]
    
    other_samples = {name: vec for name, vec in samples.items() if name != reference_sample}
    other_names = list(other_samples.keys())
    other_vectors = list(other_samples.values())
    
    similarities = jaccard_similarity(reference_vector, other_vectors)
    
    print(f"\nSamples with similar expression to '{reference_sample}':")
    for name, sim in zip(other_names, similarities):
        shared_genes = np.sum(np.array(reference_vector) & np.array(samples[name]))
        total_genes = np.sum(np.array(reference_vector) | np.array(samples[name]))
        sample_type = "Cancer-like" if sim > 0.4 else "Treatment-like" if sim > 0.2 else "Normal-like"
        print(f"  {name:>16}: {sim:.3f} ({sample_type}) - {shared_genes}/{total_genes} genes")
    
    # Expression profile clustering
    sample_names = list(samples.keys())
    sample_vectors = np.array(list(samples.values()))
    expression_similarity = jaccard_similarity(sample_vectors)
    
    print("\nExpression profile similarity matrix (for sample classification):")
    print(f"{'':>16}", " ".join(f"{name[:10]:>10}" for name in sample_names))
    for i, name in enumerate(sample_names):
        row_str = " ".join(f"{expression_similarity[i, j]:>10.3f}" for j in range(len(sample_names)))
        print(f"{name[:16]:>16} {row_str}")


if __name__ == "__main__":
    example_pure_numpy_usage()
    example_with_file_io()
    example_axis_operations()
    example_performance_optimized()
    example_error_handling()
    example_special_cases()
    example_market_basket_analysis()
    example_text_document_similarity()
    example_bioinformatics_application()