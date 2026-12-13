# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Graph Edit Distance (Bipartite Approximation) for labeled graphs.

The graph edit distance (GED) between two labeled graphs is the minimum total
cost of node/edge edit operations that transforms one graph into the other.

Allowed operations:
- Node insertion (cost: insert_cost)
- Node deletion (cost: delete_cost)
- Node relabeling (cost: substitute_cost if labels differ, 0 if same)
- Edge insertion (cost: edge_cost)
- Edge deletion (cost: edge_cost)

.. warning::
    Computing exact GED is NP-hard. This implementation uses the
    **Riesen-Bunke (2009) bipartite approximation**: the Hungarian algorithm
    fixes a node mapping, and the result is the exact cost of the complete
    edit path that mapping induces. That path really transforms one graph
    into the other, so the result is an **upper bound** on the true graph edit
    distance, and it is exact whenever the mapping is optimal. It runs in
    polynomial time O((n+m)^3).

Properties:
- Non-negative: d(G1, G2) >= 0
- Identity: d(G, G) = 0 when node labels are unique (the default, where a
  node's label is its name)
- Symmetric under equal insert/delete costs
- Upper bound on exact GED (may overestimate, never underestimates)

Graph input formats:
- Adjacency dict: {"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]}
- Nodes+edges dict: {"nodes": ["A", "B"], "edges": [("A", "B")]}
- Custom objects with user-provided get_nodes / get_edges / get_node_label
"""

from collections.abc import Callable

import numpy as np

from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_graph_input,
    index_graph,
    compute_graph_edit_distance,
    index_structure_collection,
    pairwise_indexed_distances,
)


class GraphEditDistance(BaseDistance):
    """
    Formula: min total cost of node and edge insertions, deletions and substitutions mapping one graph to the other
    Graph edit distance metric using bipartite approximation.
    
    Computes an approximate GED between two undirected labeled graphs using the
    Riesen-Bunke (2009) bipartite matching heuristic with the Hungarian algorithm.
    
    .. warning::
        This is an **approximation** that produces an **upper bound** on the
        exact graph edit distance. The exact GED problem is NP-hard.
    
    This implementation:
    - Accepts graphs as adjacency dicts, nodes+edges dicts, or custom objects
    - Auto-detects adjacency dict and nodes+edges dict formats
    - Supports custom accessor functions for arbitrary graph representations
    - Supports custom costs for node and edge operations
    - Handles undirected graphs
    - Pairwise mode: compute(graphs) with a list or tuple of graphs returns
      the n x n matrix
    
    Examples:
        >>> from distmeasures.structure import GraphEditDistance
        >>> ged = GraphEditDistance()
        
        >>> # Adjacency dict format
        >>> g1 = {"A": ["B"], "B": ["A"]}
        >>> g2 = {"A": ["B", "C"], "B": ["A"], "C": ["A"]}
        >>> ged.compute(g1, g2)  # Insert node C + edge A-C
        2.0
        
        >>> # Identical graphs
        >>> ged.compute(g1, g1)
        0.0
        
        >>> # Nodes+edges format
        >>> g1 = {"nodes": ["X", "Y"], "edges": [("X", "Y")]}
        >>> g2 = {"nodes": ["X", "Z"], "edges": [("X", "Z")]}
        >>> ged.compute(g1, g2)  # Relabel Y -> Z
        1.0
    """
    
    @property
    def name(self) -> str:
        return "graph_edit"
    
    def compute(
        self,
        x,
        y=None,
        axis: int = 0,
        insert_cost: float = 1.0,
        delete_cost: float = 1.0,
        substitute_cost: float = 1.0,
        edge_cost: float = 1.0,
        get_nodes: Callable | None = None,
        get_edges: Callable | None = None,
        get_node_label: Callable | None = None,
    ) -> float | np.ndarray:
        """
        Compute approximate graph edit distance between two labeled graphs.
        
        Uses the Riesen-Bunke (2009) bipartite approximation, which provides
        an **upper bound** on the exact GED in O((n+m)^3) time.
        
        Args:
            x: First graph (adjacency dict, nodes+edges dict, or custom)
            y: Second graph, or None for pairwise mode, in which case x is a
               list or tuple of graphs and the result is their n x n matrix
            axis: Ignored for structure distances (exists for API consistency)
            insert_cost: Cost of inserting a node (default: 1.0)
            delete_cost: Cost of deleting a node (default: 1.0)
            substitute_cost: Cost of relabeling a node when labels differ (default: 1.0)
            edge_cost: Cost of inserting or deleting an edge (default: 1.0)
            get_nodes: Optional callable(graph) -> list of nodes
            get_edges: Optional callable(graph) -> list of (node, node) tuples
            get_node_label: Optional callable(graph, node) -> label
        
        Returns:
            float: Approximate graph edit distance (upper bound on exact
            GED), or an n x n np.ndarray in pairwise mode
        
        Raises:
            TypeError: If inputs are not valid graph types, or if pairwise
                mode is given something other than a list or tuple of graphs
        
        Notes:
            This is an APPROXIMATION. The result is the cost of an actual edit
            path, so it is an upper bound on the true minimum-cost edit
            distance. The exact GED is NP-hard.
            
            Pairwise mode costs one approximation per pair, O((n+m)^3) each.
        
        Examples:
            >>> ged = GraphEditDistance()
            
            >>> # Insert a node
            >>> g1 = {"A": []}
            >>> g2 = {"A": ["B"], "B": ["A"]}
            >>> ged.compute(g1, g2)  # insert B + edge A-B
            2.0
            
            >>> # Custom costs
            >>> ged.compute(g1, g2, insert_cost=3.0, edge_cost=0.5)
            3.5
        """
        if y is None:
            return self._compute_pairwise(
                x, insert_cost, delete_cost, substitute_cost, edge_cost,
                get_nodes, get_edges, get_node_label
            )

        # Validate and resolve accessor functions
        get_nodes_fn, get_edges_fn, get_node_label_fn = validate_graph_input(
            x, get_nodes, get_edges, get_node_label
        )
        # Also validate y with the same accessors
        validate_graph_input(y, get_nodes_fn, get_edges_fn, get_node_label_fn)
        
        # Preprocess both graphs into indexed form
        g1_indexed = index_graph(x, get_nodes_fn, get_edges_fn, get_node_label_fn)
        g2_indexed = index_graph(y, get_nodes_fn, get_edges_fn, get_node_label_fn)
        
        # Run bipartite approximation
        return compute_graph_edit_distance(
            g1_indexed, g2_indexed,
            insert_cost, delete_cost, substitute_cost, edge_cost
        )

    def _compute_pairwise(self, graphs, insert_cost: float, delete_cost: float,
                          substitute_cost: float, edge_cost: float,
                          get_nodes: Callable | None, get_edges: Callable | None,
                          get_node_label: Callable | None):
        """Distance matrix over a list or tuple of graphs.

        Each graph is indexed once. Entry [i, j] is exactly what
        compute(graphs[i], graphs[j]) returns; with equal insert and delete
        costs that is symmetric, so only one triangle is computed.
        """
        def index_one(graph):
            accessors = validate_graph_input(graph, get_nodes, get_edges, get_node_label)
            return index_graph(graph, *accessors)

        indexed = index_structure_collection(graphs, "graph", index_one)
        return pairwise_indexed_distances(
            indexed,
            lambda g1, g2: compute_graph_edit_distance(
                g1, g2, insert_cost, delete_cost, substitute_cost, edge_cost),
            symmetric=(insert_cost == delete_cost),
        )


def graph_edit_distance(
    x,
    y=None,
    axis: int = 0,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    edge_cost: float = 1.0,
    get_nodes: Callable | None = None,
    get_edges: Callable | None = None,
    get_node_label: Callable | None = None,
) -> float | np.ndarray:
    """
    Compute approximate graph edit distance between labeled graphs.
    
    The graph edit distance is the minimum cost of node/edge insertions,
    deletions, and relabelings needed to transform one graph into another.
    
    .. warning::
        This returns an **approximate** (upper bound) result using the
        Riesen-Bunke (2009) bipartite matching heuristic. Computing
        exact graph edit distance is NP-hard.
    
    Uses the Hungarian algorithm with O((n+m)^3) time and O((n+m)^2) space.
    
    Args:
        x: First graph (adjacency dict, nodes+edges dict, or custom)
        y: Second graph, or None for pairwise mode over a list of graphs
        axis: Ignored for structure distances (exists for API consistency)
        insert_cost: Cost of inserting a node (default: 1.0)
        delete_cost: Cost of deleting a node (default: 1.0)
        substitute_cost: Cost of relabeling when labels differ (default: 1.0)
        edge_cost: Cost of inserting or deleting an edge (default: 1.0)
        get_nodes: Optional callable(graph) -> list of nodes
        get_edges: Optional callable(graph) -> list of (node, node) tuples
        get_node_label: Optional callable(graph, node) -> label
    
    Returns:
        float: Approximate graph edit distance (upper bound on exact GED)
    
    Examples:
        >>> from distmeasures.structure import graph_edit_distance
        
        >>> # Identical graphs
        >>> g = {"A": ["B"], "B": ["A"]}
        >>> graph_edit_distance(g, g)
        0.0
        
        >>> # Relabel one node
        >>> g1 = {"A": ["B"], "B": ["A"]}
        >>> g2 = {"A": ["C"], "C": ["A"]}
        >>> graph_edit_distance(g1, g2)  # Relabel B -> C
        1.0
        
        >>> # Add a node + edge
        >>> g1 = {"A": []}
        >>> g2 = {"A": ["B"], "B": ["A"]}
        >>> graph_edit_distance(g1, g2)  # Insert B + edge A-B
        2.0
        
        >>> # Nodes+edges dict format
        >>> g1 = {"nodes": ["A", "B"], "edges": [("A", "B")]}
        >>> g2 = {"nodes": ["A", "B", "C"], "edges": [("A", "B"), ("B", "C")]}
        >>> graph_edit_distance(g1, g2)  # Insert C + edge B-C
        2.0
        
        >>> # Custom graph objects
        >>> class MyGraph:
        ...     def __init__(self, n, e):
        ...         self.n = n
        ...         self.e = e
        >>> graph_edit_distance(
        ...     MyGraph(["A"], []), MyGraph(["B"], []),
        ...     get_nodes=lambda g: g.n,
        ...     get_edges=lambda g: g.e,
        ...     get_node_label=lambda g, n: n)
        1.0
    
    See Also:
        - edit_distance: Edit distance for flat sequences
        - tree_edit_distance: Exact edit distance for ordered trees
        - GraphEditDistance: Class-based interface
    """
    calculator = GraphEditDistance()
    return calculator.compute(
        x, y, axis, insert_cost, delete_cost, substitute_cost, edge_cost,
        get_nodes, get_edges, get_node_label
    )