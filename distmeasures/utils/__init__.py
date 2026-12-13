# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Utils package for distance calculations.

This package provides utility functions organized into seven main categories:
- Math utilities: Mathematical operations and safe computations
- Validation utilities: Input validation and error checking
- Preprocessing utilities: Data normalization and preparation
- Binary utilities: Functions specific to binary data operations
- Angular utilities: Functions specific to angular/cosine computations
- Categorical utilities: Functions specific to categorical data operations
- Memory utilities: Memory management for large-scale computations
- Structure utilities: Functions specific to sequence/structure operations
"""

from .math_utils import (
    safe_divide, safe_log, safe_log10,
    solve_triangular_lower,cholesky_solve_distances,
    fallback_matrix_solve, compute_pairwise_cholesky,
    validate_covariance_matrix, is_positive_definite, check_positive_semidefinite,
    safe_arccos
)
from .validation import (
    validate_axis,
    validate_vectors,
    validate_point_to_array_dimensions,
    validate_array_shapes,
    validate_non_negative
)
from .preprocessing import (
    normalize_input,
    validate_axis,
    get_computation_mode,
    prepare_axis_computation,
    prepare_pairwise_computation
)
from .binary_utils import (
    validate_binary_data,
    to_binary,
    compute_binary_intersections,
    compute_binary_unions,
    compute_binary_differences,
    compute_binary_cardinalities,
    binary_contingency_matrix,
    to_bool_array,
    validate_binary_shapes_for_similarity,
    compute_binary_matches,
    check_empty_inputs
)
from .angular_utils import (
    dot_product,
    safe_cosine_similarity,
    compute_pairwise_cosine_broadcasting,
    compute_point_to_array_cosine,
    normalize_vectors_safe,
    center_vectors,
    center_pairwise_vectors,
    standardize_rows,
    pearson_paired,
    pearson_pairwise_matrix,
)
from .categorical_utils import (
    validate_categorical_data,
    check_empty_categorical_inputs,
    to_categorical_array,
    validate_categorical_shapes_for_similarity,
    compute_categorical_matches,
    compute_categorical_valid_comparisons,
    compute_categorical_mismatches,
    categorical_summary_statistics,
    safe_categorical_divide,
    has_missing_values,
    count_missing_values,
    get_valid_attribute_count,
    get_attribute_distinct_counts,
    compute_eskin_similarity_scores,
    compute_attribute_frequencies,
    compute_iof_scores,
    compute_of_scores,
    compute_gower_similarity_scores,
    compute_attribute_probabilities,
    compute_goodall_dissimilarity,
    compute_goodall_scores,
    compute_gambaryan_scores,
    compute_lin_scores,
    compute_lin_weights,
    compute_smirnov_scores
)
from .distribution_utils import (
    validate_distribution,
    normalize_distribution,
    add_smoothing,
    validate_distribution_pair,
    safe_log_ratio,
    is_valid_distribution,
    compute_distribution_summary,
    compute_bhattacharyya_coefficient,
    safe_ratio_with_min,
    safe_chi_square_ratio
)
from .information_utils import (
    compute_entropy,
    compute_joint_entropy,
    compute_contingency_table,
    compute_mutual_information,
    compute_entropy_from_samples,
    validate_discrete_samples,
    compute_variation_of_information
)
from .memory_utils import (
    get_available_memory,
    estimate_memory_usage,
    estimate_broadcasting_memory,
    estimate_chunked_memory,
    should_use_broadcasting,
    get_optimal_memory_strategy,
    calculate_optimal_chunk_size_advanced,
    calculate_optimal_chunk_size,
    chunked_pairwise_computation,
    symmetric_chunked_pairwise_computation,
    adaptive_pairwise_computation,
    create_pairwise_distance_func,
    memory_efficient_pairwise,
    create_pairwise_similarity_func,
    memory_efficient_pairwise_similarity,
    compiled_pairwise,
    compiled_cross,
)
from .structure_utils import (
    validate_sequence_input,
    validate_sequence_pair,
    normalize_sequence,
    check_empty_sequences,
    validate_sequences_for_pairwise,
    compute_dp_table,
    compute_edit_distance_optimized,
    pairwise_structure_distances,
    compute_damerau_levenshtein_optimized,
    compute_lcs_length,
    compute_lcs_distance,
    compute_smith_waterman,
    compute_jaro_similarity,
    compute_jaro_winkler_similarity,
    IndexedTree,
    default_get_label,
    default_get_children,
    validate_tree_input,
    index_tree,
    compute_tree_edit_distance,
    IndexedGraph,
    default_get_nodes,
    default_get_edges,
    default_get_node_label,
    validate_graph_input,
    index_graph,
    build_ged_cost_matrix,
    compute_graph_edit_distance,
    edit_path_cost,
    index_structure_collection,
    pairwise_indexed_distances,
)

__all__ = [
    # Math utilities
    'safe_divide',
    'safe_log',
    'safe_log10',
    'solve_triangular_lower',
    'cholesky_solve_distances',
    'fallback_matrix_solve',
    'compute_pairwise_cholesky',
    'validate_covariance_matrix',
    'is_positive_definite',
    'check_positive_semidefinite',
    'safe_arccos',
    
    # Validation utilities
    'validate_axis',
    'validate_vectors',
    'validate_point_to_array_dimensions',
    'validate_array_shapes',
    'validate_non_negative',
    
    # Preprocessing utilities
    'normalize_input',
    'get_computation_mode',
    'prepare_axis_computation',
    'prepare_pairwise_computation',

    # Binary utilities
    'validate_binary_data',
    'to_binary',
    'compute_binary_intersections',
    'compute_binary_unions',
    'compute_binary_differences',
    'compute_binary_cardinalities',
    'binary_contingency_matrix',
    'to_bool_array',
    'validate_binary_shapes_for_similarity',
    'compute_binary_matches',
    'check_empty_inputs',
    
    # Angular utilities
    'dot_product',
    'safe_cosine_similarity',
    'compute_pairwise_cosine_broadcasting',
    'compute_point_to_array_cosine',
    'normalize_vectors_safe',
    'center_vectors',
    'center_pairwise_vectors',
    'standardize_rows',
    'pearson_paired',
    'pearson_pairwise_matrix',

    # Categorical utilities
    'validate_categorical_data',
    'check_empty_categorical_inputs',
    'to_categorical_array',
    'validate_categorical_shapes_for_similarity',
    'compute_categorical_matches',
    'compute_categorical_valid_comparisons',
    'compute_categorical_mismatches',
    'categorical_summary_statistics',
    'safe_categorical_divide',
    'has_missing_values',
    'count_missing_values',
    'get_valid_attribute_count',
    'get_attribute_distinct_counts',
    'compute_eskin_similarity_scores',
    'compute_attribute_frequencies',
    'compute_iof_scores',
    'compute_of_scores',
    'compute_gower_similarity_scores',
    'compute_attribute_probabilities',
    'compute_goodall_dissimilarity',
    'compute_goodall_scores',
    'compute_gambaryan_scores',
    'compute_lin_scores',
    'compute_lin_weights',
    'compute_smirnov_scores',

    # Distribution utilities
    'validate_distribution',
    'normalize_distribution',
    'add_smoothing',
    'validate_distribution_pair',
    'safe_log_ratio',
    'is_valid_distribution',
    'compute_distribution_summary',
    'compute_bhattacharyya_coefficient',
    'safe_ratio_with_min',
    'safe_chi_square_ratio',

    # Information utilities
    'compute_entropy',
    'compute_joint_entropy',
    'compute_contingency_table',
    'compute_mutual_information',
    'compute_entropy_from_samples',
    'validate_discrete_samples',
    'compute_variation_of_information',
    
    # Memory utilities - Core functions
    'get_available_memory',
    'estimate_memory_usage',
    'estimate_broadcasting_memory',
    'estimate_chunked_memory',
    'should_use_broadcasting',
    'get_optimal_memory_strategy',
    
    # Memory utilities - Chunk size calculation
    'calculate_optimal_chunk_size_advanced',
    'calculate_optimal_chunk_size',
    
    # Memory utilities - Computation strategies
    'chunked_pairwise_computation',
    'symmetric_chunked_pairwise_computation',
    'adaptive_pairwise_computation',
    'create_pairwise_distance_func',
    'memory_efficient_pairwise',
    
    # Memory utilities - Similarity-specific functions
    'create_pairwise_similarity_func',
    'memory_efficient_pairwise_similarity',
    'compiled_pairwise',
    'compiled_cross',
    
    # Structure utilities
    'validate_sequence_input',
    'validate_sequence_pair',
    'normalize_sequence',
    'check_empty_sequences',
    'validate_sequences_for_pairwise',
    'compute_dp_table',
    'compute_edit_distance_optimized',
    'pairwise_structure_distances',
    "compute_damerau_levenshtein_optimized",
    "compute_lcs_length",
    "compute_lcs_distance",
    "compute_smith_waterman",
    "compute_jaro_similarity",
    "compute_jaro_winkler_similarity",
    
    # Tree utilities
    'IndexedTree',
    'default_get_label',
    'default_get_children',
    'validate_tree_input',
    'index_tree',
    'compute_tree_edit_distance',
    
    # Graph utilities
    'IndexedGraph',
    'default_get_nodes',
    'default_get_edges',
    'default_get_node_label',
    'validate_graph_input',
    'index_graph',
    'build_ged_cost_matrix',
    'compute_graph_edit_distance',
    'edit_path_cost',
    'index_structure_collection',
    'pairwise_indexed_distances',
]