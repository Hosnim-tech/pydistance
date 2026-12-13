# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tree Edit Distance (Zhang-Shasha) implementation for ordered labeled trees.

The tree edit distance between two ordered labeled trees is the minimum total
cost of a sequence of node edit operations that transforms one tree into the other.

Allowed operations:
- Insertion of a node (cost: insert_cost)
- Deletion of a node (cost: delete_cost)
- Relabeling a node (cost: substitute_cost if labels differ, 0 if same)

Uses the Zhang-Shasha (1989) algorithm:
- Time complexity: O(n1 * n2 * min(d1, l1) * min(d2, l2)), worst case O(n1^2 * n2^2)
- Space complexity: O(n1 * n2)

Properties:
- Symmetric under equal insert/delete costs: d(T1, T2) = d(T2, T1)
- Non-negative: d(T1, T2) >= 0
- Identity: d(T, T) = 0
- Satisfies triangle inequality

Tree input formats:
- Tuple: ("label", [child1, child2, ...])
- Dict: {"label": "...", "children": [child1, child2, ...]}
- Custom objects with user-provided get_label / get_children callables
"""

from collections.abc import Callable

import numpy as np

from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_tree_input,
    index_tree,
    compute_tree_edit_distance,
    index_structure_collection,
    pairwise_indexed_distances,
)


class TreeEditDistance(BaseDistance):
    """
    Formula: Zhang-Shasha: forest distances over keyroots, each a min of delete, insert and relabel
    Tree edit distance metric using the Zhang-Shasha algorithm.
    
    Computes the minimum cost to transform one ordered labeled tree into
    another via node insertions, deletions, and relabelings.
    
    This implementation:
    - Accepts trees as nested tuples, dicts, or custom objects
    - Auto-detects tuple and dict formats
    - Supports custom accessor functions for arbitrary tree representations
    - Supports custom costs for each operation type
    
    Examples:
        >>> from distmeasures.structure import TreeEditDistance
        >>> ted = TreeEditDistance()
        
        >>> # Tuple format: (label, [children])
        >>> t1 = ("A", [("B", []), ("C", [])])
        >>> t2 = ("A", [("B", []), ("D", [])])
        >>> ted.compute(t1, t2)  # Relabel C -> D
        1.0
        
        >>> # Dict format
        >>> t1 = {"label": "A", "children": [{"label": "B", "children": []}]}
        >>> t2 = {"label": "A", "children": []}
        >>> ted.compute(t1, t2)  # Delete B
        1.0
        
        >>> # Single leaf nodes
        >>> ted.compute(("X", []), ("Y", []))  # Relabel X -> Y
        1.0
    """
    
    @property
    def name(self) -> str:
        return "tree_edit"
    
    def compute(
        self,
        x,
        y=None,
        axis: int = 0,
        insert_cost: float = 1.0,
        delete_cost: float = 1.0,
        substitute_cost: float = 1.0,
        get_label: Callable | None = None,
        get_children: Callable | None = None,
    ) -> float | np.ndarray:
        """
        Compute tree edit distance between two ordered labeled trees.
        
        Args:
            x: First tree (tuple, dict, or custom object)
            y: Second tree, or None for pairwise mode, in which case x is a
               list or tuple of trees and the result is their n x n matrix
            axis: Ignored for structure distances (exists for API consistency)
            insert_cost: Cost of inserting a node (default: 1.0)
            delete_cost: Cost of deleting a node (default: 1.0)
            substitute_cost: Cost of relabeling a node when labels differ (default: 1.0)
            get_label: Optional callable(node) -> label for custom tree formats
            get_children: Optional callable(node) -> list[node] for custom tree formats
        
        Returns:
            float: Tree edit distance between x and y, or an n x n np.ndarray
            in pairwise mode
        
        Raises:
            TypeError: If inputs are not valid tree types, or if pairwise mode
                is given something other than a list or tuple of trees
        
        Notes:
            Pairwise mode costs one Zhang-Shasha run per pair, O(n^2 * m^2)
            in the worst case for trees of n and m nodes.
            
            The axis parameter is ignored for structure distances.
        
        Examples:
            >>> ted = TreeEditDistance()
            
            >>> # Relabel one node
            >>> t1 = ("A", [("B", []), ("C", [])])
            >>> t2 = ("A", [("B", []), ("D", [])])
            >>> ted.compute(t1, t2)
            1.0
            
            >>> # Insert a subtree
            >>> t1 = ("A", [("B", [])])
            >>> t2 = ("A", [("B", []), ("C", [])])
            >>> ted.compute(t1, t2)
            1.0
            
            >>> # Custom costs
            >>> ted.compute(t1, t2, insert_cost=2.0)
            2.0
        """
        if y is None:
            return self._compute_pairwise(
                x, insert_cost, delete_cost, substitute_cost,
                get_label, get_children
            )

        # Validate and resolve accessor functions
        get_label_fn, get_children_fn = validate_tree_input(
            x, get_label, get_children
        )
        # Also validate y with the same accessors
        validate_tree_input(y, get_label_fn, get_children_fn)
        
        # Preprocess both trees into indexed form
        t1_indexed = index_tree(x, get_label_fn, get_children_fn)
        t2_indexed = index_tree(y, get_label_fn, get_children_fn)
        
        # Run Zhang-Shasha DP
        return compute_tree_edit_distance(
            t1_indexed, t2_indexed,
            insert_cost, delete_cost, substitute_cost
        )

    def _compute_pairwise(self, trees, insert_cost: float, delete_cost: float,
                          substitute_cost: float, get_label: Callable | None,
                          get_children: Callable | None):
        """Distance matrix over a list or tuple of trees.

        Each tree is indexed once. Entry [i, j] is exactly what
        compute(trees[i], trees[j]) returns; with equal insert and delete
        costs that is symmetric, so only one triangle is computed.
        """
        def index_one(tree):
            accessors = validate_tree_input(tree, get_label, get_children)
            return index_tree(tree, *accessors)

        indexed = index_structure_collection(trees, "tree", index_one)
        return pairwise_indexed_distances(
            indexed,
            lambda t1, t2: compute_tree_edit_distance(
                t1, t2, insert_cost, delete_cost, substitute_cost),
            symmetric=(insert_cost == delete_cost),
        )


def tree_edit_distance(
    x,
    y=None,
    axis: int = 0,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    get_label: Callable | None = None,
    get_children: Callable | None = None,
) -> float | np.ndarray:
    """
    Compute tree edit distance (Zhang-Shasha) between ordered labeled trees.
    
    The tree edit distance is the minimum cost of node insertions, deletions,
    and relabelings needed to transform one tree into another.
    
    This implementation uses the Zhang-Shasha (1989) algorithm with
    O(n1^2 * n2^2) worst-case time and O(n1 * n2) space.
    
    Args:
        x: First tree (tuple, dict, or custom object)
        y: Second tree, or None for pairwise mode over a list of trees
        axis: Ignored for structure distances (exists for API consistency)
        insert_cost: Cost of inserting a node (default: 1.0)
        delete_cost: Cost of deleting a node (default: 1.0)
        substitute_cost: Cost of relabeling when labels differ (default: 1.0)
        get_label: Optional callable(node) -> label for custom formats
        get_children: Optional callable(node) -> list[node] for custom formats
    
    Returns:
        float: Tree edit distance
    
    Examples:
        >>> from distmeasures.structure import tree_edit_distance
        
        >>> # Identical trees
        >>> t = ("A", [("B", []), ("C", [])])
        >>> tree_edit_distance(t, t)
        0.0
        
        >>> # Relabel one leaf
        >>> t1 = ("A", [("B", []), ("C", [])])
        >>> t2 = ("A", [("B", []), ("D", [])])
        >>> tree_edit_distance(t1, t2)
        1.0
        
        >>> # Delete + relabel
        >>> t1 = ("A", [("B", [("D", []), ("E", [])]), ("C", [])])
        >>> t2 = ("A", [("B", []), ("F", [])])
        >>> tree_edit_distance(t1, t2)  # delete D, E; relabel C->F
        3.0
        
        >>> # Dict format
        >>> t1 = {"label": "root", "children": [
        ...     {"label": "a", "children": []},
        ...     {"label": "b", "children": []}
        ... ]}
        >>> t2 = {"label": "root", "children": [
        ...     {"label": "a", "children": []}
        ... ]}
        >>> tree_edit_distance(t1, t2)  # delete b
        1.0
        
        >>> # Custom tree objects
        >>> class Node:
        ...     def __init__(self, val, kids=None):
        ...         self.val = val
        ...         self.kids = kids or []
        >>> n1 = Node("A", [Node("B")])
        >>> n2 = Node("A", [Node("C")])
        >>> tree_edit_distance(n1, n2,
        ...     get_label=lambda n: n.val,
        ...     get_children=lambda n: n.kids)
        1.0
    
    See Also:
        - edit_distance: Edit distance for flat sequences (strings, lists)
        - TreeEditDistance: Class-based interface
    """
    calculator = TreeEditDistance()
    return calculator.compute(
        x, y, axis, insert_cost, delete_cost, substitute_cost,
        get_label, get_children
    )
