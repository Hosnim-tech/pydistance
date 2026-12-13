# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Utility functions for structure distance computations.

This module provides validation and helper functions for structure-based distances
such as edit distance, tree edit distance, and graph edit distance.

Structure distances operate on sequences (strings, lists of symbols) rather than
numeric arrays, requiring different validation and handling patterns.
"""

from typing import Any
from collections.abc import Callable, Sequence
import numpy as np


# Type alias for sequence inputs
SequenceInput = str | Sequence[Any]


def validate_sequence_input(x: Any) -> None:
    """
    Validate that input is a valid sequence for structure distance computation.
    
    Valid inputs are:
    - str: String sequences (characters are elements)
    - list/tuple: Sequences of comparable elements
    
    Args:
        x: Input to validate
        
    Raises:
        TypeError: If input is not a valid sequence type
        
    Examples:
        >>> validate_sequence_input("hello")  # OK
        >>> validate_sequence_input([1, 2, 3])  # OK
        >>> validate_sequence_input(("a", "b"))  # OK
        >>> validate_sequence_input(123)  # Raises TypeError
    """
    if x is None:
        raise TypeError("Input cannot be None for sequence distance computation")
    
    if isinstance(x, (str, list, tuple)):
        return  # Valid sequence types
    
    # Check for numpy arrays - convert to list
    if isinstance(x, np.ndarray):
        if x.ndim > 1:
            raise TypeError(
                f"Numpy arrays for sequence distance must be 1D, got shape {x.shape}"
            )
        return  # 1D numpy array is acceptable
    
    raise TypeError(
        f"Expected str, list, tuple, or 1D numpy array for sequence distance, "
        f"got {type(x).__name__}"
    )


def validate_sequence_pair(x: Any, y: Any) -> None:
    """
    Validate a pair of sequences for distance computation.
    
    Args:
        x: First sequence
        y: Second sequence
        
    Raises:
        TypeError: If either input is not a valid sequence type
    """
    validate_sequence_input(x)
    validate_sequence_input(y)


def normalize_sequence(x: SequenceInput) -> list[Any]:
    """
    Convert a sequence input to a normalized list format.
    
    This ensures consistent handling regardless of input type.
    
    Args:
        x: Input sequence (str, list, tuple, or 1D numpy array)
        
    Returns:
        List of elements from the sequence
        
    Examples:
        >>> normalize_sequence("hello")
        ['h', 'e', 'l', 'l', 'o']
        >>> normalize_sequence([1, 2, 3])
        [1, 2, 3]
        >>> normalize_sequence(("a", "b"))
        ['a', 'b']
    """
    if isinstance(x, str):
        return list(x)
    elif isinstance(x, np.ndarray):
        return x.tolist()
    elif isinstance(x, tuple):
        return list(x)
    elif isinstance(x, list):
        return x  # Already a list
    else:
        # Fallback for other sequence types
        return list(x)


def check_empty_sequences(
    x: SequenceInput, 
    y: SequenceInput,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0
) -> tuple[bool, float]:
    """
    Check for empty sequence edge cases and return appropriate distance.
    
    When one sequence is empty, the distance is the cost of inserting/deleting
    all elements from the other sequence, scaled by the appropriate operation cost.
    
    Args:
        x: First sequence
        y: Second sequence
        insert_cost: Cost per insertion (used when x is empty, elements must be inserted)
        delete_cost: Cost per deletion (used when y is empty, elements must be deleted)
        
    Returns:
        Tuple of (is_edge_case, distance):
        - If both empty: (True, 0.0)
        - If x empty: (True, len(y) * insert_cost), to insert all of y
        - If y empty: (True, len(x) * delete_cost), to delete all of x
        - Otherwise: (False, 0.0); the caller computes normally
        
    Examples:
        >>> check_empty_sequences("", "")
        (True, 0.0)
        >>> check_empty_sequences("", "abc")
        (True, 3.0)
        >>> check_empty_sequences("", "abc", insert_cost=2.0)
        (True, 6.0)
        >>> check_empty_sequences("hello", "world")
        (False, 0.0)
    """
    len_x = len(x)
    len_y = len(y)
    
    if len_x == 0 and len_y == 0:
        return (True, 0.0)
    elif len_x == 0:
        return (True, float(len_y) * insert_cost)
    elif len_y == 0:
        return (True, float(len_x) * delete_cost)
    else:
        return (False, 0.0)


def validate_sequences_for_pairwise(sequences: Any) -> list[SequenceInput]:
    """
    Validate and prepare a collection of sequences for pairwise distance computation.
    
    Args:
        sequences: Collection of sequences (list of strings, list of lists, etc.)
        
    Returns:
        List of validated sequences
        
    Raises:
        TypeError: If input is not a valid collection of sequences
        ValueError: If collection is empty
    """
    if sequences is None:
        raise TypeError("Sequences collection cannot be None")
    
    if not isinstance(sequences, (list, tuple)):
        raise TypeError(
            f"Expected list or tuple of sequences for pairwise computation, "
            f"got {type(sequences).__name__}"
        )
    
    if len(sequences) == 0:
        raise ValueError("Cannot compute pairwise distances on empty sequence collection")
    
    # Validate each sequence
    validated = []
    for i, seq in enumerate(sequences):
        try:
            validate_sequence_input(seq)
            validated.append(seq)
        except TypeError as e:
            raise TypeError(f"Invalid sequence at index {i}: {e}")
    
    return validated


def compute_dp_table(
    x: list[Any], 
    y: list[Any],
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> np.ndarray:
    """
    Compute the full dynamic programming table for edit distance.
    
    This is useful for debugging or when the full table is needed
    (e.g., for backtrace to find actual edit operations).
    
    Args:
        x: First sequence (as list)
        y: Second sequence (as list)
        insert_cost: Cost of insertion operation
        delete_cost: Cost of deletion operation
        substitute_cost: Cost of substitution (applied when elements differ)
        
    Returns:
        2D numpy array of shape (len(x)+1, len(y)+1) containing edit distances
        
    Notes:
        For space-efficient computation, use compute_edit_distance_optimized instead.
    """
    n, m = len(x), len(y)
    
    # Initialize DP table
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    
    # Base cases
    for i in range(n + 1):
        dp[i, 0] = i * delete_cost
    for j in range(m + 1):
        dp[0, j] = j * insert_cost
    
    # Fill the table
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if x[i - 1] == y[j - 1]:
                # Match - no cost
                dp[i, j] = dp[i - 1, j - 1]
            else:
                # Minimum of three operations
                dp[i, j] = min(
                    dp[i - 1, j] + delete_cost,      # Delete from x
                    dp[i, j - 1] + insert_cost,      # Insert into x
                    dp[i - 1, j - 1] + substitute_cost  # Substitute
                )
    
    return dp


def compute_edit_distance_optimized(
    x: list[Any], 
    y: list[Any],
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> float:
    """
    Compute edit distance using space-optimized dynamic programming.
    
    Uses only O(min(n, m)) space by keeping only two rows of the DP table.
    
    Args:
        x: First sequence (as list)
        y: Second sequence (as list)
        insert_cost: Cost of insertion operation
        delete_cost: Cost of deletion operation
        substitute_cost: Cost of substitution (applied when elements differ)
        
    Returns:
        Minimum edit distance as float
        
    Notes:
        Time complexity: O(n * m)
        Space complexity: O(min(n, m))
    """
    n, m = len(x), len(y)
    
    # Optimize by making y the shorter sequence (for space efficiency)
    if n < m:
        x, y = y, x
        n, m = m, n
        # Swap costs accordingly
        insert_cost, delete_cost = delete_cost, insert_cost

    from .sequence_kernels import edit_compiled, encode_pair
    codes = encode_pair(x, y)
    if codes is not None:
        return edit_compiled(*codes, float(insert_cost), float(delete_cost),
                             float(substitute_cost))

    # Use two rows: previous and current
    prev_row = np.zeros(m + 1, dtype=np.float64)
    curr_row = np.zeros(m + 1, dtype=np.float64)
    
    # Initialize first row (base case: empty x to y[0:j])
    for j in range(m + 1):
        prev_row[j] = j * insert_cost
    
    # Fill row by row
    for i in range(1, n + 1):
        curr_row[0] = i * delete_cost  # Base case: x[0:i] to empty y
        
        for j in range(1, m + 1):
            if x[i - 1] == y[j - 1]:
                # Match - no cost
                curr_row[j] = prev_row[j - 1]
            else:
                # Minimum of three operations
                curr_row[j] = min(
                    prev_row[j] + delete_cost,      # Delete from x
                    curr_row[j - 1] + insert_cost,  # Insert into x
                    prev_row[j - 1] + substitute_cost  # Substitute
                )
        
        # Swap rows
        prev_row, curr_row = curr_row, prev_row
    
    # Result is in prev_row after final swap
    return float(prev_row[m])


def pairwise_structure_distances(
    # Any, matching validate_sequences_for_pairwise below, which is the first
    # thing this does and the only thing that decides what a collection is.
    sequences: Any,
    distance_fn,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> 'np.ndarray':
    """
    Compute pairwise distances between all sequences in a collection.
    
    This is a shared helper that eliminates pairwise-loop duplication
    across structure distance classes. It uses a simple symmetric loop
    rather than the chunked machinery used for numeric distances, since
    sequences have variable lengths making memory estimation unpredictable.
    
    Args:
        sequences: List of validated sequences to compare
        distance_fn: Callable(x, y, insert_cost, delete_cost, substitute_cost) -> float
        insert_cost: Cost of insertion
        delete_cost: Cost of deletion
        substitute_cost: Cost of substitution
        
    Returns:
        2D numpy array of pairwise distances
    """
    validated = validate_sequences_for_pairwise(sequences)
    n = len(validated)

    # No shortcut for n == 1: the loops below already produce the 1x1 matrix,
    # and they route it through distance_fn like every other diagonal entry.
    # Returning 0.0 directly would be wrong for the similarities, whose
    # self-comparison is 1.0 (Jaro) or the self-alignment score (Smith-Waterman).
    distances = np.zeros((n, n), dtype=np.float64)
    is_symmetric = (insert_cost == delete_cost)

    # The diagonal goes through distance_fn too: a similarity's self-comparison is not 0.
    for i in range(n):
        distances[i, i] = distance_fn(
            validated[i], validated[i],
            insert_cost, delete_cost, substitute_cost
        )

    for i in range(n):
        for j in range(i + 1, n):
            d = distance_fn(
                validated[i], validated[j],
                insert_cost, delete_cost, substitute_cost
            )
            distances[i, j] = d

            if is_symmetric:
                distances[j, i] = d
            else:
                distances[j, i] = distance_fn(
                    validated[j], validated[i],
                    insert_cost, delete_cost, substitute_cost
                )

    return distances


def index_structure_collection(items: Any, kind: str, index_one: Callable[[Any], Any]) -> list:
    """Index every tree or graph of a pairwise collection.

    Args:
        items: The collection, a list or tuple
        kind: "tree" or "graph", for the error messages
        index_one: Callable validating and indexing one item

    Returns:
        The indexed items, in order

    Raises:
        TypeError: If items is not a list or tuple, or if one of its items is
            not a valid tree or graph. A single tree in tuple form is itself a
            tuple, so the second message names the item that failed.
    """
    if not isinstance(items, (list, tuple)):
        raise TypeError(
            f"Pairwise {kind} edit distance (y omitted) takes a list or tuple "
            f"of {kind}s, got {type(items).__name__}. To compare two {kind}s, "
            f"pass both."
        )
    indexed = []
    for k, item in enumerate(items):
        try:
            indexed.append(index_one(item))
        except TypeError as exc:
            raise TypeError(
                f"Pairwise mode takes a list or tuple of {kind}s; item {k} is "
                f"not a {kind}: {exc}"
            ) from exc
    return indexed


def pairwise_indexed_distances(indexed: list, distance_fn: Callable[[Any, Any], float],
                               symmetric: bool) -> np.ndarray:
    """Distance matrix over pre-indexed trees or graphs.

    Args:
        indexed: Items as returned by index_structure_collection
        distance_fn: Callable(a, b) -> float on two indexed items
        symmetric: Whether distance_fn(a, b) == distance_fn(b, a), in which
            case only the upper triangle is computed

    Returns:
        n x n array whose [i, j] entry is distance_fn(indexed[i], indexed[j])
    """
    n = len(indexed)
    result = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i if symmetric else 0, n):
            result[i, j] = distance_fn(indexed[i], indexed[j])
            if symmetric:
                result[j, i] = result[i, j]
    return result


# =============================================================================
# Tree Edit Distance Utilities (Zhang-Shasha Algorithm)
# =============================================================================


class IndexedTree:
    """
    Post-order indexed tree for Zhang-Shasha tree edit distance computation.
    
    Stores the result of preprocessing a tree into arrays indexed by
    post-order position, enabling efficient DP computation.
    
    Attributes:
        labels: List of node labels in post-order
        leftmost_leaf: l(i) = post-order index of leftmost leaf of subtree rooted at i
        children: children[i] = list of post-order indices of children of node i
        keyroots: Sorted list of keyroot post-order indices
        node_count: Total number of nodes in the tree
    """
    
    __slots__ = ['labels', 'leftmost_leaf', 'children', 'keyroots', 'node_count']
    
    def __init__(self, labels, leftmost_leaf, children, keyroots, node_count):
        self.labels = labels
        self.leftmost_leaf = leftmost_leaf
        self.children = children
        self.keyroots = keyroots
        self.node_count = node_count
    
    def __repr__(self):
        return f"IndexedTree(node_count={self.node_count}, keyroots={self.keyroots})"


def default_get_label(node) -> Any:
    """
    Extract label from a tree node, auto-detecting tuple or dict format.
    
    Supported formats:
    - Tuple: (label, children_list) → returns label
    - Dict: {"label": ..., "children": [...]} → returns label value
    
    Args:
        node: Tree node in tuple or dict format
        
    Returns:
        The node's label
        
    Raises:
        TypeError: If node format is not recognized
        
    Examples:
        >>> default_get_label(("A", []))
        'A'
        >>> default_get_label({"label": "A", "children": []})
        'A'
    """
    if isinstance(node, (tuple, list)) and len(node) == 2:
        return node[0]
    elif isinstance(node, dict) and "label" in node:
        return node["label"]
    else:
        raise TypeError(
            f"Cannot extract label from node of type {type(node).__name__}. "
            f"Expected (label, children) tuple or {{'label': ..., 'children': [...]}} dict. "
            f"For custom tree formats, provide get_label and get_children callables."
        )


def default_get_children(node) -> list:
    """
    Extract children from a tree node, auto-detecting tuple or dict format.
    
    Supported formats:
    - Tuple: (label, children_list) → returns children_list
    - Dict: {"label": ..., "children": [...]} → returns children list
    
    Args:
        node: Tree node in tuple or dict format
        
    Returns:
        List of child nodes (may be empty for leaf nodes)
        
    Raises:
        TypeError: If node format is not recognized
        
    Examples:
        >>> default_get_children(("A", [("B", [])]))
        [('B', [])]
        >>> default_get_children({"label": "A", "children": []})
        []
    """
    if isinstance(node, (tuple, list)) and len(node) == 2:
        children = node[1]
        if children is None:
            return []
        return list(children)
    elif isinstance(node, dict) and "children" in node:
        children = node.get("children")
        if children is None:
            return []
        return list(children)
    else:
        raise TypeError(
            f"Cannot extract children from node of type {type(node).__name__}. "
            f"Expected (label, children) tuple or {{'label': ..., 'children': [...]}} dict. "
            f"For custom tree formats, provide get_label and get_children callables."
        )


def validate_tree_input(
    tree: Any,
    get_label: Callable[[Any], Any] | None = None,
    get_children: Callable[[Any], list] | None = None,
) -> tuple[Callable[[Any], Any], Callable[[Any], list]]:
    """
    Validate a tree input and resolve accessor functions.
    
    Args:
        tree: Tree root node
        get_label: Optional callable to extract label from a node
        get_children: Optional callable to extract children from a node
        
    Returns:
        Tuple of (get_label_fn, get_children_fn): the resolved accessor functions
        
    Raises:
        TypeError: If tree is None or accessors are not callable
        ValueError: If tree format cannot be auto-detected
    """
    if tree is None:
        raise TypeError("Tree input cannot be None")
    
    # Resolve accessor functions
    if get_label is None:
        get_label = default_get_label
    elif not callable(get_label):
        raise TypeError(f"get_label must be callable, got {type(get_label).__name__}")
    
    if get_children is None:
        get_children = default_get_children
    elif not callable(get_children):
        raise TypeError(f"get_children must be callable, got {type(get_children).__name__}")
    
    # Validate that accessors work on the root node
    try:
        get_label(tree)
    except Exception as e:
        raise TypeError(f"Failed to extract label from tree root: {e}")
    
    try:
        get_children(tree)
    except Exception as e:
        raise TypeError(f"Failed to extract children from tree root: {e}")
    
    return get_label, get_children


def index_tree(
    root: Any,
    get_label: Callable[[Any], Any] | None = None,
    get_children: Callable[[Any], list] | None = None,
) -> IndexedTree:
    """
    Preprocess a tree into post-order indexed form for Zhang-Shasha algorithm.
    
    Performs a post-order traversal and builds:
    - labels[i]: label of node at post-order index i (1-indexed)
    - leftmost_leaf[i]: post-order index of leftmost leaf descendant of node i
    - keyroots: nodes where l(node) != l(parent), plus the root
    
    Args:
        root: Root node of the tree
        get_label: Callable(node) -> label (auto-detected if None)
        get_children: Callable(node) -> list[node] (auto-detected if None)
        
    Returns:
        IndexedTree with all arrays populated
        
    Examples:
        >>> tree = ("A", [("B", [("D", []), ("E", [])]), ("C", [])])
        >>> it = index_tree(tree)
        >>> it.node_count
        5
        >>> it.labels  # post-order: D, E, B, C, A
        [None, 'D', 'E', 'B', 'C', 'A']
    """
    get_label, get_children = validate_tree_input(root, get_label, get_children)
    
    # Phase 1: Post-order traversal to assign indices and collect labels
    # We use 1-based indexing (index 0 is unused) to match the classic algorithm
    # Both lists start with a placeholder so that real entries begin at 1.
    labels: list[Any] = [None]
    children_map: list[list[int] | None] = [None]
    
    # Iterative post-order traversal using explicit stack
    # Stack entries: (node, is_processed)
    # We also track parent index for keyroot computation
    post_order_index = {}  # node id -> post-order index
    node_stack = [(root, False)]
    parent_of = {}  # post-order index -> parent post-order index
    
    counter = 0
    
    while node_stack:
        node, processed = node_stack.pop()
        
        if processed:
            # All children have been processed, assign post-order index
            counter += 1
            node_id = id(node)
            post_order_index[node_id] = counter
            labels.append(get_label(node))
            
            # Record children indices
            child_nodes = get_children(node)
            child_indices = [post_order_index[id(c)] for c in child_nodes]
            children_map.append(child_indices)
            
            # Record parent relationships
            for ci in child_indices:
                parent_of[ci] = counter
        else:
            # Push self as processed, then push children (right to left for correct order)
            node_stack.append((node, True))
            child_nodes = get_children(node)
            for child in reversed(child_nodes):
                node_stack.append((child, False))
    
    node_count = counter
    
    # Phase 2: Compute leftmost leaf for each node
    leftmost_leaf = [0] * (node_count + 1)  # 1-indexed
    
    for i in range(1, node_count + 1):
        if not children_map[i]:
            # Leaf node: leftmost leaf is itself
            leftmost_leaf[i] = i
        else:
            # Internal node: leftmost leaf of its leftmost child
            # index 0 is the unused placeholder, so a real entry is always a
            # list - and this branch only runs when the test above found it
            # non-empty. The `or []` states that without an assert, which
            # python -O would strip.
            children = children_map[i] or []
            leftmost_leaf[i] = leftmost_leaf[children[0]]
    
    # Phase 3: Compute keyroots
    # A node is a keyroot if it has a left sibling, i.e. l(node) != l(parent)
    # The root is always a keyroot
    keyroots_set = set()
    keyroots_set.add(node_count)  # Root is always a keyroot
    
    for i in range(1, node_count + 1):
        if i in parent_of:
            parent_idx = parent_of[i]
            if leftmost_leaf[i] != leftmost_leaf[parent_idx]:
                keyroots_set.add(i)
    
    keyroots = sorted(keyroots_set)
    
    return IndexedTree(
        labels=labels,
        leftmost_leaf=leftmost_leaf,
        children=children_map,
        keyroots=keyroots,
        node_count=node_count
    )


def compute_tree_edit_distance(
    t1: IndexedTree,
    t2: IndexedTree,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> float:
    """
    Compute tree edit distance using the Zhang-Shasha algorithm.
    
    Given two preprocessed (indexed) trees, computes the minimum cost
    to transform t1 into t2 via node insert/delete/relabel operations.
    
    Args:
        t1: First tree (preprocessed via index_tree)
        t2: Second tree (preprocessed via index_tree)
        insert_cost: Cost of inserting a node
        delete_cost: Cost of deleting a node
        substitute_cost: Cost of relabeling a node (0 if labels match)
        
    Returns:
        Minimum edit distance as float
        
    Notes:
        Time complexity: O(n1 * n2 * min(d1, l1) * min(d2, l2))
        where n = node count, d = depth, l = leaf count.
        In the worst case this is O(n1^2 * n2^2).
        
        Space complexity: O(n1 * n2)
    """
    n1 = t1.node_count
    n2 = t2.node_count
    
    # Tree distance matrix: td[i][j] = tree edit distance between
    # subtree rooted at i in t1 and subtree rooted at j in t2
    # Using 1-indexed, so size is (n1+1) x (n2+1)
    td = np.zeros((n1 + 1, n2 + 1), dtype=np.float64)
    
    # Shorthand references
    l1 = t1.leftmost_leaf
    l2 = t2.leftmost_leaf
    labels1 = t1.labels
    labels2 = t2.labels
    
    # Iterate over all pairs of keyroots
    for kr1 in t1.keyroots:
        for kr2 in t2.keyroots:
            # Compute forest distance for this keyroot pair
            # fd[i][j] represents the forest distance between
            # the forest in t1 from l(kr1) to i and the forest in t2 from l(kr2) to j
            
            # We index fd relative to l(kr1)-1 and l(kr2)-1
            # fd array dimensions: from l(kr1)-1..kr1 × l(kr2)-1..kr2
            fd_rows = kr1 - l1[kr1] + 2  # include the base row
            fd_cols = kr2 - l2[kr2] + 2  # include the base col
            fd = np.zeros((fd_rows, fd_cols), dtype=np.float64)
            
            # Base offset so fd[i - (l1[kr1]-1)][j - (l2[kr2]-1)] maps to tree node i, j
            base_i = l1[kr1] - 1
            base_j = l2[kr2] - 1
            
            # Base cases: delete all nodes from forest
            for i_idx in range(1, fd_rows):
                fd[i_idx][0] = fd[i_idx - 1][0] + delete_cost
            
            # Base cases: insert all nodes into forest
            for j_idx in range(1, fd_cols):
                fd[0][j_idx] = fd[0][j_idx - 1] + insert_cost
            
            # Fill the forest distance matrix
            for i_idx in range(1, fd_rows):
                i = base_i + i_idx  # actual post-order index in t1
                for j_idx in range(1, fd_cols):
                    j = base_j + j_idx  # actual post-order index in t2
                    
                    # Relabel cost: 0 if labels match, substitute_cost otherwise
                    if labels1[i] == labels2[j]:
                        relabel = 0.0
                    else:
                        relabel = substitute_cost
                    
                    if l1[i] == l1[kr1] and l2[j] == l2[kr2]:
                        # Both i and j are on the leftmost path from their keyroots
                        # Forest distance = tree distance
                        fd[i_idx][j_idx] = min(
                            fd[i_idx - 1][j_idx] + delete_cost,
                            fd[i_idx][j_idx - 1] + insert_cost,
                            fd[i_idx - 1][j_idx - 1] + relabel
                        )
                        # Save as tree distance
                        td[i][j] = fd[i_idx][j_idx]
                    else:
                        # Use previously computed tree distance
                        # l1[i]-1 and l2[j]-1 need to be mapped to fd indices
                        li_fd = l1[i] - 1 - base_i  # fd index for l1[i]-1
                        lj_fd = l2[j] - 1 - base_j  # fd index for l2[j]-1
                        
                        fd[i_idx][j_idx] = min(
                            fd[i_idx - 1][j_idx] + delete_cost,
                            fd[i_idx][j_idx - 1] + insert_cost,
                            fd[li_fd][lj_fd] + td[i][j]
                        )
    
    return float(td[n1][n2])


# =============================================================================
# Graph Edit Distance Utilities (Bipartite Approximation)
# =============================================================================


class IndexedGraph:
    """
    Preprocessed graph for graph edit distance computation.
    
    Stores node labels and an adjacency matrix for efficient cost computation.
    
    Attributes:
        node_labels: List of node labels (0-indexed)
        adjacency: 2D numpy bool array, adjacency[i][j] = True if edge i-j exists
        node_count: Number of nodes
        edge_count: Number of edges (undirected, counted once)
    """
    
    __slots__ = ['node_labels', 'adjacency', 'node_count', 'edge_count']
    
    def __init__(self, node_labels, adjacency, node_count, edge_count):
        self.node_labels = node_labels
        self.adjacency = adjacency
        self.node_count = node_count
        self.edge_count = edge_count
    
    def __repr__(self):
        return (f"IndexedGraph(node_count={self.node_count}, "
                f"edge_count={self.edge_count})")


def default_get_nodes(graph) -> list:
    """
    Extract node list from a graph, auto-detecting format.
    
    Supported formats:
    - Adjacency dict: {"A": ["B"], "B": ["A"]} → keys are nodes
    - Nodes+edges dict: {"nodes": [...], "edges": [...]} → nodes list
    
    Args:
        graph: Graph in adjacency dict or nodes+edges dict format
        
    Returns:
        List of node identifiers
        
    Raises:
        TypeError: If format is not recognized
        
    Examples:
        >>> default_get_nodes({"A": ["B"], "B": ["A"]})
        ['A', 'B']
        >>> default_get_nodes({"nodes": ["A", "B"], "edges": [("A", "B")]})
        ['A', 'B']
    """
    if not isinstance(graph, dict):
        raise TypeError(
            f"Cannot extract nodes from type {type(graph).__name__}. "
            f"Expected adjacency dict or {{'nodes': [...], 'edges': [...]}} dict. "
            f"For custom formats, provide get_nodes, get_edges, and get_node_label."
        )
    
    if "nodes" in graph:
        # Nodes+edges dict format
        return list(graph["nodes"])
    else:
        # Adjacency dict format: keys are nodes
        return list(graph.keys())


def default_get_edges(graph) -> list:
    """
    Extract edge list from a graph, auto-detecting format.
    
    Returns edges as a list of (node1, node2) tuples. For adjacency dicts,
    each undirected edge is returned once (deduplicated).
    
    Args:
        graph: Graph in adjacency dict or nodes+edges dict format
        
    Returns:
        List of (node1, node2) tuples
        
    Examples:
        >>> sorted(default_get_edges({"A": ["B"], "B": ["A"]}))
        [('A', 'B')]
        >>> default_get_edges({"nodes": ["A", "B"], "edges": [("A", "B")]})
        [('A', 'B')]
    """
    if not isinstance(graph, dict):
        raise TypeError(
            f"Cannot extract edges from type {type(graph).__name__}. "
            f"Expected adjacency dict or {{'nodes': [...], 'edges': [...]}} dict."
        )
    
    if "edges" in graph:
        return list(graph["edges"])
    else:
        # Adjacency dict: collect edges, deduplicate
        edges = set()
        for node, neighbors in graph.items():
            for neighbor in neighbors:
                edge = tuple(sorted([str(node), str(neighbor)]))
                edges.add(edge)
        # Return with original node types
        result = []
        seen = set()
        for node, neighbors in graph.items():
            for neighbor in neighbors:
                str_key = tuple(sorted([str(node), str(neighbor)]))
                if str_key not in seen:
                    seen.add(str_key)
                    result.append((node, neighbor))
        return result


def default_get_node_label(graph, node) -> Any:
    """
    Extract label for a node, auto-detecting format.
    
    For adjacency dicts, the node itself is its label.
    For nodes+edges dicts, the node itself is its label.
    
    Args:
        graph: The graph object
        node: The node whose label to extract
        
    Returns:
        The node's label
    """
    return node


def validate_graph_input(
    graph: Any,
    get_nodes: Callable[[Any], list] | None = None,
    get_edges: Callable[[Any], list] | None = None,
    get_node_label: Callable[[Any, Any], Any] | None = None,
) -> tuple[Callable[[Any], list], Callable[[Any], list], Callable[[Any, Any], Any]]:
    """
    Validate a graph input and resolve accessor functions.
    
    Args:
        graph: Graph object
        get_nodes: Optional callable(graph) -> list of nodes
        get_edges: Optional callable(graph) -> list of (node, node) tuples
        get_node_label: Optional callable(graph, node) -> label
        
    Returns:
        Tuple of (get_nodes_fn, get_edges_fn, get_node_label_fn)
        
    Raises:
        TypeError: If graph is None or accessors are not callable
    """
    if graph is None:
        raise TypeError("Graph input cannot be None")
    
    if get_nodes is None:
        get_nodes = default_get_nodes
    elif not callable(get_nodes):
        raise TypeError(f"get_nodes must be callable, got {type(get_nodes).__name__}")
    
    if get_edges is None:
        get_edges = default_get_edges
    elif not callable(get_edges):
        raise TypeError(f"get_edges must be callable, got {type(get_edges).__name__}")
    
    if get_node_label is None:
        get_node_label = default_get_node_label
    elif not callable(get_node_label):
        raise TypeError(f"get_node_label must be callable, got {type(get_node_label).__name__}")
    
    # Validate that accessors work
    try:
        nodes = get_nodes(graph)
    except Exception as e:
        raise TypeError(f"Failed to extract nodes from graph: {e}")
    
    try:
        get_edges(graph)
    except Exception as e:
        raise TypeError(f"Failed to extract edges from graph: {e}")
    
    if nodes:
        try:
            get_node_label(graph, nodes[0])
        except Exception as e:
            raise TypeError(f"Failed to extract label for node {nodes[0]}: {e}")
    
    return get_nodes, get_edges, get_node_label


def index_graph(graph, get_nodes=None, get_edges=None, get_node_label=None) -> IndexedGraph:
    """
    Preprocess a graph into indexed form for GED computation.
    
    Builds a node label list and adjacency matrix from the input graph.
    
    Args:
        graph: Graph object (adjacency dict, nodes+edges dict, or custom)
        get_nodes: Callable(graph) -> list of nodes
        get_edges: Callable(graph) -> list of (node, node)
        get_node_label: Callable(graph, node) -> label
        
    Returns:
        IndexedGraph with labels and adjacency matrix
        
    Examples:
        >>> g = {"A": ["B", "C"], "B": ["A"], "C": ["A"]}
        >>> ig = index_graph(g)
        >>> ig.node_count
        3
        >>> ig.edge_count
        2
    """
    get_nodes, get_edges, get_node_label = validate_graph_input(
        graph, get_nodes, get_edges, get_node_label
    )
    
    nodes = get_nodes(graph)
    edges = get_edges(graph)
    n = len(nodes)
    
    # Build node index mapping
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Build labels array
    node_labels = [get_node_label(graph, node) for node in nodes]
    
    # Build adjacency matrix
    adjacency = np.zeros((n, n), dtype=bool)
    edge_count = 0
    
    for u, v in edges:
        if u in node_to_idx and v in node_to_idx:
            i, j = node_to_idx[u], node_to_idx[v]
            if not adjacency[i][j]:  # count each edge once
                edge_count += 1
            adjacency[i][j] = True
            adjacency[j][i] = True  # undirected
    
    return IndexedGraph(
        node_labels=node_labels,
        adjacency=adjacency,
        node_count=n,
        edge_count=edge_count
    )


def _node_substitute_cost(
    g1: IndexedGraph, i: int,
    g2: IndexedGraph, j: int,
    substitute_cost: float,
    edge_cost: float
) -> float:
    """
    Compute cost of substituting node i in g1 with node j in g2.
    
    Includes node relabel cost + edge structure difference cost.
    """
    # Node label cost
    cost = 0.0 if g1.node_labels[i] == g2.node_labels[j] else substitute_cost
    
    # Edge structure difference:
    # Count edges incident to i in g1 and j in g2
    # For each: edges present in one but not matchable in the other cost edge_cost
    edges_i = int(np.sum(g1.adjacency[i]))
    edges_j = int(np.sum(g2.adjacency[j]))
    
    # The edge difference cost is the absolute difference in degree
    # This is a lower bound on the edge edit cost for this node pair
    cost += abs(edges_i - edges_j) * edge_cost
    
    return cost


def _node_delete_cost(
    g: IndexedGraph, i: int,
    delete_cost: float,
    edge_cost: float
) -> float:
    """Cost of deleting node i: node deletion + all incident edges."""
    edges_i = int(np.sum(g.adjacency[i]))
    return delete_cost + edges_i * edge_cost


def _node_insert_cost(
    g: IndexedGraph, j: int,
    insert_cost: float,
    edge_cost: float
) -> float:
    """Cost of inserting node j: node insertion + all incident edges."""
    edges_j = int(np.sum(g.adjacency[j]))
    return insert_cost + edges_j * edge_cost


def build_ged_cost_matrix(
    g1: IndexedGraph,
    g2: IndexedGraph,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    edge_cost: float = 1.0
) -> np.ndarray:
    """
    Build the (n1+n2) × (n1+n2) cost matrix for bipartite GED approximation.
    
    The matrix encodes all possible node operations:
    - Top-left (n1×n2): substitution costs
    - Top-right (n1×n1): deletion costs (diagonal)
    - Bottom-left (n2×n2): insertion costs (diagonal)
    - Bottom-right (n2×n1): zero (dummy-to-dummy)
    
    Args:
        g1, g2: Indexed graphs
        insert_cost: Cost per node insertion
        delete_cost: Cost per node deletion
        substitute_cost: Cost per node relabeling (when labels differ)
        edge_cost: Cost per edge insertion/deletion
        
    Returns:
        Cost matrix of shape (n1+n2, n1+n2)
    """
    n1 = g1.node_count
    n2 = g2.node_count
    size = n1 + n2
    
    C = np.full((size, size), np.inf, dtype=np.float64)
    
    # Top-left: substitution costs (n1 × n2)
    for i in range(n1):
        for j in range(n2):
            C[i][j] = _node_substitute_cost(
                g1, i, g2, j, substitute_cost, edge_cost
            )
    
    # Top-right: deletion costs (n1 × n1, diagonal only)
    for i in range(n1):
        C[i][n2 + i] = _node_delete_cost(g1, i, delete_cost, edge_cost)
    
    # Bottom-left: insertion costs (n2 × n2, diagonal only)
    for j in range(n2):
        C[n1 + j][j] = _node_insert_cost(g2, j, insert_cost, edge_cost)
    
    # Bottom-right: dummy-to-dummy = 0 (n2 × n1)
    for i in range(n2):
        for j in range(n1):
            C[n1 + i][n2 + j] = 0.0
    
    return C


def compute_graph_edit_distance(
    g1: IndexedGraph,
    g2: IndexedGraph,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    edge_cost: float = 1.0
) -> float:
    """
    Compute approximate graph edit distance using bipartite matching.

    Uses the Riesen-Bunke (2009) bipartite approximation:
    1. Build a cost matrix encoding all node edit operations, each with an
       estimate of the edge operations it implies
    2. Solve the assignment problem with the Hungarian algorithm, which fixes
       a node mapping
    3. Return the exact cost of the complete edit path that mapping induces

    Step 3 is what makes the result an upper bound on the exact graph edit
    distance: it is the cost of an edit path that really transforms g1 into
    g2. The assignment cost from step 2 is not: its edge terms are per-node
    estimates, which can miss structural differences altogether (two different
    graphs with the same degrees score 0) or count one edge from both of its
    endpoints. The exact GED problem is NP-hard.

    Args:
        g1, g2: Indexed graphs (preprocessed via index_graph)
        insert_cost: Cost of inserting a node
        delete_cost: Cost of deleting a node
        substitute_cost: Cost of relabeling a node (when labels differ)
        edge_cost: Cost of inserting or deleting an edge
        
    Returns:
        Approximate graph edit distance as float (upper bound on exact GED)
        
    Notes:
        Time complexity: O((n1+n2)^3) where n1, n2 are node counts
        Space complexity: O((n1+n2)^2)
        
        Uses scipy.optimize.linear_sum_assignment for the Hungarian algorithm.
    """
    from scipy.optimize import linear_sum_assignment
    
    n1 = g1.node_count
    n2 = g2.node_count
    
    # Handle empty graphs
    if n1 == 0 and n2 == 0:
        return 0.0
    if n1 == 0:
        # Insert all nodes and edges of g2
        return n2 * insert_cost + g2.edge_count * edge_cost
    if n2 == 0:
        # Delete all nodes and edges of g1
        return n1 * delete_cost + g1.edge_count * edge_cost
    
    # Build cost matrix and solve assignment
    C = build_ged_cost_matrix(g1, g2, insert_cost, delete_cost, substitute_cost, edge_cost)
    row_ind, col_ind = linear_sum_assignment(C)
    forward = {int(i): int(j) for i, j in zip(row_ind, col_ind) if i < n1 and j < n2}

    # The same problem posed from g2's side is the transposed matrix, with the
    # same optimum; but where several assignments tie, the solver may settle
    # on a different one, and the two can induce edit paths of different
    # cost. Both are real edit paths from g1 to g2, so the cheaper is still an
    # upper bound - and taking it makes the result symmetric whenever
    # insert_cost == delete_cost, which one direction alone does not.
    row_ind, col_ind = linear_sum_assignment(C.T)
    backward = {int(j): int(i) for i, j in zip(row_ind, col_ind) if i < n2 and j < n1}

    return min(
        edit_path_cost(g1, g2, mapping, insert_cost, delete_cost,
                       substitute_cost, edge_cost)
        for mapping in (forward, backward)
    )


def edit_path_cost(
    g1: IndexedGraph,
    g2: IndexedGraph,
    mapping: dict[int, int],
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    edge_cost: float = 1.0
) -> float:
    """
    Exact cost of the edit path that a node mapping induces.

    Nodes of g1 in the mapping are substituted (free when the labels agree);
    the other nodes of g1 are deleted and the nodes of g2 that nothing maps
    onto are inserted. An edge of g1 is kept when its two endpoints are mapped
    onto adjacent nodes of g2 and deleted otherwise; every edge of g2 that no
    kept edge lands on is inserted.

    Args:
        g1, g2: Indexed graphs
        mapping: Node index in g1 -> node index in g2, injective
        insert_cost, delete_cost, substitute_cost, edge_cost: As for
            compute_graph_edit_distance

    Returns:
        Total cost of the induced edit path
    """
    src = np.fromiter(mapping.keys(), dtype=int, count=len(mapping))
    dst = np.fromiter(mapping.values(), dtype=int, count=len(mapping))

    relabelled = sum(g1.node_labels[i] != g2.node_labels[j] for i, j in mapping.items())
    node_ops = (relabelled * substitute_cost
                + (g1.node_count - len(mapping)) * delete_cost
                + (g2.node_count - len(mapping)) * insert_cost)

    # Both adjacency matrices are symmetric, so the upper triangle (diagonal
    # included, for self-loops) counts every kept edge exactly once.
    kept = int(np.triu(g1.adjacency[np.ix_(src, src)]
                       & g2.adjacency[np.ix_(dst, dst)]).sum())
    edge_ops = (g1.edge_count - kept) + (g2.edge_count - kept)

    return float(node_ops + edge_ops * edge_cost)


# =============================================================================
# Damerau–Levenshtein (OSA Variant) Utilities
# =============================================================================


def compute_damerau_levenshtein_optimized(
    x: list,
    y: list,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    transpose_cost: float = 1.0,
) -> float:
    """
    Compute Damerau–Levenshtein distance (Optimal String Alignment variant).

    Uses a full DP table rather than a two-row optimisation because transpositions
    require access to D(i-2, j-2), making row-swapping impractical.

    Recurrence:
        D(i, j) = min(
            D(i-1, j)   + delete_cost,
            D(i,   j-1) + insert_cost,
            D(i-1, j-1) + δ(x[i], y[j]),
            D(i-2, j-2) + transpose_cost    if x[i]==y[j-1] and x[i-1]==y[j]
        )

    where δ(a, b) = 0 if a == b else substitute_cost.

    Args:
        x: First sequence (as list)
        y: Second sequence (as list)
        insert_cost: Cost of insertion
        delete_cost: Cost of deletion
        substitute_cost: Cost of substitution (applied when elements differ)
        transpose_cost: Cost of transposing two adjacent elements

    Returns:
        Damerau–Levenshtein distance as float

    Notes:
        Time complexity:  O(n * m)
        Space complexity: O(n * m), since transpositions need the full table

        This is the OSA variant: transpositions are restricted to non-overlapping
        adjacent pairs. The result may violate the triangle inequality.
    """
    import numpy as np

    from .sequence_kernels import encode_pair, osa_compiled
    codes = encode_pair(x, y)
    if codes is not None:
        return osa_compiled(*codes, float(insert_cost), float(delete_cost),
                            float(substitute_cost), float(transpose_cost))

    n, m = len(x), len(y)

    # Full DP table (1-indexed for clarity; row 0 / col 0 are base cases)
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)

    for i in range(n + 1):
        dp[i, 0] = i * delete_cost
    for j in range(m + 1):
        dp[0, j] = j * insert_cost

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0.0 if x[i - 1] == y[j - 1] else substitute_cost

            dp[i, j] = min(
                dp[i - 1, j] + delete_cost,       # deletion
                dp[i, j - 1] + insert_cost,        # insertion
                dp[i - 1, j - 1] + cost,           # substitution / match
            )

            # Transposition: x[i-1] == y[j-2] and x[i-2] == y[j-1]
            if i > 1 and j > 1 and x[i - 1] == y[j - 2] and x[i - 2] == y[j - 1]:
                dp[i, j] = min(dp[i, j], dp[i - 2, j - 2] + transpose_cost)

    return float(dp[n, m])


# =============================================================================
# LCS Utilities
# =============================================================================


def compute_lcs_length(x: list, y: list) -> int:
    """
    Compute the length of the Longest Common Subsequence of x and y.

    Uses space-optimised dynamic programming (two rows only).

    Recurrence:
        L(i, j) = 0                                  if i == 0 or j == 0
        L(i, j) = L(i-1, j-1) + 1                   if x[i] == y[j]
        L(i, j) = max(L(i-1, j), L(i, j-1))         otherwise

    Args:
        x: First sequence (as list, non-empty)
        y: Second sequence (as list, non-empty)

    Returns:
        LCS length as int

    Notes:
        Time complexity:  O(n * m)
        Space complexity: O(min(n, m))
    """
    import numpy as np

    n, m = len(x), len(y)

    # Make y the shorter sequence for space efficiency
    if n < m:
        x, y = y, x
        n, m = m, n

    from .sequence_kernels import encode_pair, lcs_compiled
    codes = encode_pair(x, y)
    if codes is not None:
        return lcs_compiled(*codes)

    prev_row = np.zeros(m + 1, dtype=np.int32)
    curr_row = np.zeros(m + 1, dtype=np.int32)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if x[i - 1] == y[j - 1]:
                curr_row[j] = prev_row[j - 1] + 1
            else:
                curr_row[j] = max(prev_row[j], curr_row[j - 1])
        prev_row, curr_row = curr_row, prev_row
        curr_row[:] = 0

    return int(prev_row[m])


def compute_lcs_distance(x: list, y: list) -> float:
    """
    Compute the LCS-derived distance between two sequences.

    d_LCS(x, y) = |x| + |y| - 2 * LCS(x, y)

    This equals the minimum number of insertions and deletions (no substitutions)
    needed to transform one sequence into the other.

    Args:
        x: First sequence (as list, non-empty)
        y: Second sequence (as list, non-empty)

    Returns:
        LCS distance as float

    Notes:
        Delegates to compute_lcs_length for the DP computation.
    """
    lcs = compute_lcs_length(x, y)
    return float(len(x) + len(y) - 2 * lcs)


# =============================================================================
# Smith–Waterman Utilities
# =============================================================================


def compute_smith_waterman(
    x: list,
    y: list,
    scoring_fn,
    gap_penalty: float = 1.0,
) -> float:
    """
    Compute Smith–Waterman local alignment score.

    Recurrence:
        H(i, j) = max(
            0,
            H(i-1, j-1) + s(x[i], y[j]),    # match/mismatch
            H(i-1, j)   - gap_penalty,        # gap in y
            H(i,   j-1) - gap_penalty,        # gap in x
        )

    score(x, y) = max_{i,j} H(i, j)

    Args:
        x: First sequence (as list, non-empty)
        y: Second sequence (as list, non-empty)
        scoring_fn: Callable(a, b) -> float for match/mismatch scoring
        gap_penalty: Non-negative linear gap penalty

    Returns:
        Maximum local alignment score as float (>= 0)

    Notes:
        Time complexity:  O(n * m)
        Space complexity: O(n * m). The full table is stored; change to two-row
                          if backtracing is never needed.
    """
    import numpy as np

    n, m = len(x), len(y)
    H = np.zeros((n + 1, m + 1), dtype=np.float64)

    best = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score = scoring_fn(x[i - 1], y[j - 1])
            H[i, j] = max(
                0.0,
                H[i - 1, j - 1] + score,
                H[i - 1, j] - gap_penalty,
                H[i, j - 1] - gap_penalty,
            )
            if H[i, j] > best:
                best = H[i, j]

    return float(best)


# =============================================================================
# Jaro Similarity Utilities
# =============================================================================

def compute_jaro_similarity(x: list, y: list) -> float:
    n, m = len(x), len(y)
    # Clamped to 0: for single-character strings max(1, 1)//2 - 1 = -1.
    window = max(0, max(n, m) // 2 - 1)

    x_matched = [False] * n
    y_matched = [False] * m
    matches = 0

    for i in range(n):
        lo = max(0, i - window)
        hi = min(m - 1, i + window)
        for j in range(lo, hi + 1):
            if not y_matched[j] and x[i] == y[j]:
                x_matched[i] = True
                y_matched[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    x_seq = [x[i] for i in range(n) if x_matched[i]]
    y_seq = [y[j] for j in range(m) if y_matched[j]]
    transpositions = sum(1 for a, b in zip(x_seq, y_seq) if a != b)
    t = transpositions / 2.0

    return (1.0 / 3.0) * (
        matches / n +
        matches / m +
        (matches - t) / matches
    )


# =============================================================================
# Jaro–Winkler Similarity Utilities
# =============================================================================


def compute_jaro_winkler_similarity(x: list, y: list, p: float = 0.1) -> float:
    """
    Compute the Jaro–Winkler similarity between two non-empty sequences.

    Formula:
        JW(x, y) = J(x, y) + ℓ * p * (1 - J(x, y))

    where:
        J(x, y) = Jaro similarity (via compute_jaro_similarity)
        ℓ       = length of the longest common prefix, capped at 4
        p       = scaling factor (must be <= 0.25 to keep result in [0, 1])

    Args:
        x: First sequence (as list, non-empty)
        y: Second sequence (as list, non-empty)
        p: Prefix scaling factor (standard: 0.1)

    Returns:
        Jaro–Winkler similarity in [0, 1]

    Notes:
        compute_jaro_similarity is called first; its cost dominates.
        Prefix computation is O(min(4, n, m)).
    """
    jaro = compute_jaro_similarity(x, y)

    # No shared characters at all, so the prefix bonus has nothing to scale.
    # Tested as <= rather than == so this does not rely on the callee returning
    # the exact literal 0.0 for that case.
    if jaro <= 0.0:
        return 0.0

    # Common prefix length, capped at 4
    prefix_len = 0
    for i in range(min(4, len(x), len(y))):
        if x[i] == y[i]:
            prefix_len += 1
        else:
            break

    return jaro + prefix_len * p * (1.0 - jaro)