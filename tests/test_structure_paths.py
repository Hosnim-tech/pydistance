# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for structure_utils' conversion, indexing and validation paths.

The sequence metrics only ever pass strings, so the tuple and generic-iterable
conversions, the full DP table, the tree and graph adapters and their type
errors are never exercised by the family suite.
"""

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.utils.structure_utils import (
    compute_dp_table,
    compute_edit_distance_optimized,
    default_get_children,
    default_get_label,
    index_graph,
    index_tree,
    normalize_sequence,
    validate_graph_input,
    validate_sequences_for_pairwise,
    validate_tree_input,
)


class TestSequenceConversion:

    @pytest.mark.parametrize("value,expected", [
        ("abc", ["a", "b", "c"]),
        ([1, 2, 3], [1, 2, 3]),
        ((1, 2, 3), [1, 2, 3]),
        (np.array([1, 2, 3]), [1, 2, 3]),
        (range(3), [0, 1, 2]),
    ])
    def test_every_supported_form(self, value, expected):
        assert normalize_sequence(value) == expected

    def test_a_bad_element_names_its_index(self):
        with pytest.raises(TypeError, match="Invalid sequence at index 1"):
            validate_sequences_for_pairwise(["ok", None, "also ok"])


class TestDynamicProgrammingTable:
    """compute_dp_table returns the whole matrix; the metrics use the
    space-optimised routine, so nothing else reaches it."""

    def test_shape_is_one_larger_than_both_inputs(self):
        table = compute_dp_table(list("kitten"), list("sitting"))
        assert table.shape == (7, 8)

    def test_first_row_and_column_are_the_prefix_costs(self):
        table = compute_dp_table(list("abc"), list("de"))
        np.testing.assert_array_equal(table[:, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(table[0, :], [0, 1, 2])

    def test_bottom_right_matches_the_optimised_routine(self):
        x, y = list("kitten"), list("sitting")
        assert compute_dp_table(x, y)[-1, -1] == compute_edit_distance_optimized(x, y)

    def test_matching_characters_cost_nothing(self):
        assert compute_dp_table(list("abc"), list("abc"))[-1, -1] == 0

    def test_custom_operation_costs_are_applied(self):
        expensive = compute_dp_table(list("a"), list("b"), substitute_cost=5.0)
        assert expensive[-1, -1] == pytest.approx(2.0)   # cheaper to delete + insert

    def test_empty_against_non_empty(self):
        assert compute_dp_table([], list("abc"))[-1, -1] == 3


class TestTreeAdapters:

    def test_default_label_and_children_for_a_dict(self):
        node = {"label": "root", "children": [{"label": "leaf", "children": []}]}
        assert default_get_label(node) == "root"
        assert len(default_get_children(node)) == 1

    @pytest.mark.parametrize("node", [("x", None), {"label": "x", "children": None}])
    def test_explicit_none_children_becomes_empty(self, node):
        """A leaf may state its childlessness as None rather than []."""
        assert default_get_children(node) == []

    @pytest.mark.parametrize("node", [{"label": "x"}, ("x",), object()])
    def test_node_without_recognisable_children_is_rejected(self, node):
        with pytest.raises(TypeError, match="Cannot extract children"):
            default_get_children(node)

    def test_unsupported_node_type_is_rejected(self):
        with pytest.raises(TypeError, match="Cannot extract label"):
            default_get_label(object())

    def test_get_label_must_be_callable(self):
        tree = {"label": "a", "children": []}
        with pytest.raises(TypeError, match="get_label must be callable"):
            validate_tree_input(tree, get_label="not callable")

    def test_get_children_must_be_callable(self):
        tree = {"label": "a", "children": []}
        with pytest.raises(TypeError, match="get_children must be callable"):
            validate_tree_input(tree, get_children="not callable")

    def test_failing_accessor_is_reported_with_context(self):
        tree = {"label": "a", "children": []}

        def boom(_):
            raise RuntimeError("no children here")

        with pytest.raises(TypeError, match="Failed to extract children"):
            validate_tree_input(tree, get_children=boom)

    def test_indexed_tree_repr_reports_its_size(self):
        indexed = index_tree({"label": "a", "children": [{"label": "b", "children": []}]})
        assert "IndexedTree(node_count=2" in repr(indexed)

    def test_tuple_form_is_accepted(self):
        indexed = index_tree(("a", [("b", [])]))
        assert indexed.node_count == 2


class TestGraphAdapters:

    ADJACENCY = {"a": ["b"], "b": ["a", "c"], "c": ["b"]}

    def test_indexed_graph_repr_reports_its_size(self):
        assert "IndexedGraph(node_count=3" in repr(index_graph(self.ADJACENCY))

    def test_get_edges_must_be_callable(self):
        with pytest.raises(TypeError, match="get_edges must be callable"):
            validate_graph_input(self.ADJACENCY, get_edges="not callable")

    def test_get_node_label_must_be_callable(self):
        with pytest.raises(TypeError, match="get_node_label must be callable"):
            validate_graph_input(self.ADJACENCY, get_node_label="not callable")

    def test_failing_edge_accessor_is_reported(self):
        def boom(_):
            raise RuntimeError("no edges")

        with pytest.raises(TypeError, match="Failed to extract edges"):
            validate_graph_input(self.ADJACENCY, get_edges=boom)

    def test_failing_label_accessor_is_reported(self):
        def boom(_graph, _node):
            raise RuntimeError("no label")

        with pytest.raises(TypeError, match="Failed to extract label"):
            validate_graph_input(self.ADJACENCY, get_node_label=boom)

    def test_unsupported_graph_type_is_rejected(self):
        with pytest.raises(TypeError):
            validate_graph_input(42)

    def test_distance_to_the_empty_graph_is_the_whole_cost(self):
        """Everything in the non-empty graph must be deleted."""
        assert get_distance("graph_edit", self.ADJACENCY, {}) > 0


class TestSequencePairwise:

    def test_single_sequence_pairwise_is_one_by_one(self):
        result = np.asarray(get_distance("edit_distance", ["only"]), dtype=float)
        assert result.shape == (1, 1)
        assert result[0, 0] == 0.0

    @pytest.mark.parametrize("name", ["edit_distance", "lcs", "jaro", "jaro_winkler",
                                      "damerau_levenshtein", "smith_waterman",
                                      "normalized_edit_sum", "normalized_edit_max"])
    def test_pairwise_diagonal_is_self_comparison(self, name):
        sequences = ["kitten", "sitting", "mitten"]
        matrix = np.asarray(get_distance(name, sequences), dtype=float)
        assert matrix.shape == (3, 3)
        for i, seq in enumerate(sequences):
            assert matrix[i, i] == pytest.approx(
                float(get_distance(name, seq, seq)), abs=1e-12)
