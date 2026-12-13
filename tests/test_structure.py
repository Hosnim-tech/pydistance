# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Structure distance metrics (Edit Distance, etc.)"""

import pytest
import numpy as np
from distmeasures.structure import *
from distmeasures import get_distance

# Shared test fixtures available to all classes
@pytest.fixture
def sample_sequences():
    """Sample sequences for testing."""
    return {
        'str1': "kitten",
        'str2': "sitting",
        'empty': "",
        'list1': ["A", "C", "G", "T"],
        'list2': ["A", "T", "G", "C"],
        'num_list1': [1, 2, 3],
        'num_list2': [1, 3, 3],
        'pairwise_words': ["cat", "bat", "rat"],
        'pairwise_dna': [["A", "A"], ["A", "C"], ["C", "C"]],
        'transposition_pair': ("ca", "ac"),          # 1 transposition
        'martha': "MARTHA",
        'marhta': "MARHTA",                          # MARTHA with transposed H/T
        'dixon': "DIXON",
        'dicksonx': "DICKSONX",
        'jellyfish': "JELLYFISH",
        'smellyfish': "SMELLYFISH",
        'dna1': "ACACACTA",
        'dna2': "AGCACACA",
        'pairwise_names': ["MARTHA", "MARHTA", "MARTIN", "DIXON"],
        'pairwise_similar': ["color", "colour", "colors"],
        'pairwise_mixed': ["abc", "bac", "bca"],
    }

class TestEditDistanceBasic:
    """Basic functional tests for Edit Distance (Levenshtein)."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.edit = EditDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        ("kitten", "sitting", 3.0),
        ("hello", "hallo", 1.0),
        ("abc", "abc", 0.0),
        ("", "", 0.0),
        ("a", "", 1.0),
        ("", "a", 1.0),
        ("abc", "", 3.0),
        ("short", "longer", 6.0),
    ])
    def test_string_distance(self, x, y, expected):
        """Test edit distance on simple strings."""
        result = self.edit.compute(x, y)
        assert result == expected
    
    def test_list_distance(self, sample_sequences):
        """Test edit distance on lists of symbols."""
        result = self.edit.compute(sample_sequences['list1'], sample_sequences['list2'])
        assert result == 2.0  # substitution C->T, substitution T->C
    
    def test_numeric_list_distance(self, sample_sequences):
        """Test edit distance on lists of numbers."""
        # [1, 2, 3] -> [1, 3, 3]
        # Depending on path: 2->3 (sub) is cost 1.0. 
        result = self.edit.compute(sample_sequences['num_list1'], sample_sequences['num_list2'])
        assert result == 1.0

    def test_return_type(self):
        """Ensure return type is float for point-to-point."""
        result = self.edit.compute("abc", "def")
        assert isinstance(result, float)


class TestEditDistanceCosts:
    """Tests for custom operation costs."""
    
    def setup_method(self):
        self.edit = EditDistance()

    def test_custom_delete_cost(self):
        """Test with custom deletion cost."""
        # "abc" -> "ac" (delete 'b')
        assert self.edit.compute("abc", "ac", delete_cost=0.5) == 0.5
        assert self.edit.compute("abc", "ac", delete_cost=2.0) == 2.0

    def test_custom_insert_cost(self):
        """Test with custom insertion cost."""
        # "a" -> "ab" (insert 'b')
        assert self.edit.compute("a", "ab", insert_cost=0.5) == 0.5
        assert self.edit.compute("a", "ab", insert_cost=2.0) == 2.0

    def test_custom_substitute_cost(self):
        """Test with custom substitution cost."""
        # "a" -> "b" (substitute 'a' -> 'b')
        assert self.edit.compute("a", "b", substitute_cost=0.1) == 0.1
        assert self.edit.compute("a", "b", substitute_cost=2.0) == 2.0

    def test_complex_cost_scenario(self):
        """Test interaction of different costs favoring one path over another."""
        # "a" -> "b"
        # Path 1: Substitute (cost 10.0)
        # Path 2: Delete 'a' (cost 1.0) then Insert 'b' (cost 1.0) = Total 2.0
        # Should choose Path 2
        result = self.edit.compute("a", "b", 
                                 substitute_cost=10.0, 
                                 insert_cost=1.0, 
                                 delete_cost=1.0)
        assert result == 2.0


class TestEditDistancePairwise:
    """Tests for pairwise distance computation."""
    
    def setup_method(self):
        self.edit = EditDistance()

    def test_pairwise_strings(self, sample_sequences):
        """Test pairwise matrix for list of strings."""
        words = sample_sequences['pairwise_words']
        # cat-bat: 1, cat-rat: 1, bat-rat: 1
        expected = np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0]
        ])
        result = self.edit.compute(words)
        np.testing.assert_array_equal(result, expected)

    def test_pairwise_lists(self, sample_sequences):
        """Test pairwise matrix for list of lists."""
        seqs = sample_sequences['pairwise_dna']
        # ["A", "A"] -> ["A", "C"] = 1 sub
        # ["A", "A"] -> ["C", "C"] = 2 sub
        # ["A", "C"] -> ["C", "C"] = 1 sub (A->C)
        expected = np.array([
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 1.0],
            [2.0, 1.0, 0.0]
        ])
        result = self.edit.compute(seqs)
        np.testing.assert_array_equal(result, expected)
        
    def test_pairwise_single_list(self):
        """Test pairwise with a single sequence vs list of sequences (broadcasting-like)."""
        # Note: The current API typically treats a single list of strings as specific pairwise request.
        # But if we pass (X, Y) where Y is None, it does pairwise on X.
        pass

    def test_pairwise_asymmetric_costs(self):
        """Test pairwise with asymmetric costs."""
        # "a" -> "aa" (insert) vs "aa" -> "a" (delete)
        seqs = ["a", "aa"]
        result = self.edit.compute(seqs, insert_cost=1.0, delete_cost=5.0)
        expected = np.array([
            [0.0, 1.0],  # "a"->"aa" is 1 insert (cost 1.0)
            [5.0, 0.0]   # "aa"->"a" is 1 delete (cost 5.0)
        ])
        np.testing.assert_array_equal(result, expected)


class TestEditDistanceValidation:
    """Tests for input validation and error handling."""
    
    def setup_method(self):
        self.edit = EditDistance()

    def test_invalid_input_types(self):
        """Test that invalid types raise TypeError."""
        with pytest.raises(TypeError):
            self.edit.compute(123, "abc")
        with pytest.raises(TypeError):
            self.edit.compute("abc", 123)
        with pytest.raises(TypeError):
            self.edit.compute(None, "abc")
            
    def test_mixed_sequence_types_in_pairwise(self):
        """Test that mixed types in a list (e.g. str and int) might fail or work depending on implementation."""
        # Our implementation likely allows Any, but if they are not comparable, it might fail?
        # Actually Sequence[Any] allows mixed types, but 'a' == 1 is False.
        # 'a' -> 1 is a substitution.
        mixed = [['a'], [1]]
        # 'a' != 1, so substitution cost 1.0
        result = self.edit.compute(mixed)
        assert result[0, 1] == 1.0


class TestEditDistanceIntegration:
    """Integration tests with Registry and IO."""
    
    def test_registry_access(self):
        """Test accessing via get_distance."""
        dist = get_distance("edit_distance", "kitten", "sitting")
        assert dist == 3.0
    
    def test_registry_with_kwargs(self):
        """Test accessing via get_distance with custom costs."""
        # deletion cost 10
        dist = get_distance("edit_distance", "abc", "ab", delete_cost=10.0)
        assert dist == 10.0

    def test_convenience_function(self):
        """Test the standalone convenience function."""
        # Assuming edit_distance function is exported
        assert edit_distance("abc", "def") == 3.0


class TestEditDistanceEdgeCases:
    """Tests for edge cases and potential performance issues."""
    
    def setup_method(self):
        self.edit = EditDistance()

    def test_unicode_strings(self):
        """Test with unicode characters."""
        # "café" -> "caffé" (insert f)
        assert self.edit.compute("café", "caffé") == 1.0
        
    def test_long_sequences(self):
        """Test with longer sequences to ensure recursion/memory is fine."""
        # 500 chars
        s1 = "a" * 1000
        s2 = "a" * 999 + "b"
        # 1 substitution at end
        assert self.edit.compute(s1, s2) == 1.0


class TestNormalizedEditDistanceSum:
    """Tests for NormalizedEditDistanceSum (divide by sum of lengths)."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.ned = NormalizedEditDistanceSum()
    
    @pytest.mark.parametrize("x,y,expected", [
        ("kitten", "sitting", 3.0 / 13),  # edit=3, len=6+7=13
        ("hello", "hallo", 1.0 / 10),      # edit=1, len=5+5=10
        ("abc", "abc", 0.0),               # identical
        ("a", "b", 0.5),                    # edit=1, len=1+1=2
        ("abc", "xyz", 0.5),                # edit=3, len=3+3=6
        ("", "", 0.0),                      # both empty
    ])
    def test_basic_normalization(self, x, y, expected):
        """Test basic normalized edit distance computation."""
        result = self.ned.compute(x, y)
        assert abs(result - expected) < 1e-10
    
    def test_range_bounded(self):
        """Ensure result is in [0, 1] for unit costs."""
        # Various test cases should all be in [0, 1]
        assert 0.0 <= self.ned.compute("apple", "orange") <= 1.0
        assert 0.0 <= self.ned.compute("a", "xyz") <= 1.0
        assert 0.0 <= self.ned.compute("hello", "world") <= 1.0
    
    def test_empty_to_nonempty(self):
        """Test empty to non-empty sequence (should be 1.0 = all inserts)."""
        # "" -> "abc" = 3 inserts / (0+3) = 1.0
        assert self.ned.compute("", "abc") == 1.0
        assert self.ned.compute("abc", "") == 1.0
    
    def test_symmetry(self):
        """Test symmetry under equal costs."""
        assert self.ned.compute("hello", "world") == self.ned.compute("world", "hello")
    
    def test_list_input(self):
        """Test with list of symbols."""
        result = self.ned.compute([1, 2, 3], [1, 3, 3])
        # 1 substitution / (3+3) = 1/6
        assert abs(result - 1.0/6) < 1e-10
    
    def test_pairwise(self):
        """Test pairwise computation."""
        words = ["cat", "bat", "cart"]
        result = self.ned.compute(words)
        
        # cat-bat: 1 / 6 = 0.1666...
        # cat-cart: 2 / 7 = 0.2857...
        # bat-cart: 3 / 7 = 0.4285...
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # diagonal
        assert abs(result[0, 1] - 1.0/6) < 1e-10
        assert result[0, 1] == result[1, 0]  # symmetric


class TestNormalizedEditDistanceMax:
    """Tests for NormalizedEditDistanceMax (divide by max length)."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.ned = NormalizedEditDistanceMax()
    
    @pytest.mark.parametrize("x,y,expected", [
        ("kitten", "sitting", 3.0 / 7),   # edit=3, max(6,7)=7
        ("hello", "hallo", 1.0 / 5),       # edit=1, max(5,5)=5
        ("abc", "abc", 0.0),                # identical
        ("a", "b", 1.0),                    # edit=1, max(1,1)=1 -> 1.0
        ("abc", "xyz", 1.0),                # edit=3, max(3,3)=3 -> 1.0
        ("", "", 0.0),                      # both empty
    ])
    def test_basic_normalization(self, x, y, expected):
        """Test basic normalized edit distance computation."""
        result = self.ned.compute(x, y)
        assert abs(result - expected) < 1e-10
    
    def test_range_bounded(self):
        """Ensure result is in [0, 1] for unit costs."""
        assert 0.0 <= self.ned.compute("apple", "orange") <= 1.0
        assert 0.0 <= self.ned.compute("a", "xyz") <= 1.0
        assert 0.0 <= self.ned.compute("hello", "world") <= 1.0
    
    def test_empty_to_nonempty(self):
        """Test empty to non-empty sequence (should be 1.0 = all inserts)."""
        # "" -> "abc" = 3 inserts / max(0,3) = 1.0
        assert self.ned.compute("", "abc") == 1.0
        assert self.ned.compute("abc", "") == 1.0
    
    def test_complete_difference(self):
        """Test that completely different strings of same length = 1.0."""
        # "aaa" vs "bbb" = 3 subs / 3 = 1.0
        assert self.ned.compute("aaa", "bbb") == 1.0
    
    def test_symmetry(self):
        """Test symmetry under equal costs."""
        assert self.ned.compute("hello", "world") == self.ned.compute("world", "hello")
    
    def test_list_input(self):
        """Test with list of symbols."""
        result = self.ned.compute([1, 2, 3], [1, 3, 3])
        # 1 substitution / max(3,3) = 1/3
        assert abs(result - 1.0/3) < 1e-10
    
    def test_pairwise(self):
        """Test pairwise computation."""
        words = ["cat", "bat", "cart"]
        result = self.ned.compute(words)
        
        # cat-bat: 1 / 3 = 0.333... (1 substitution c->b)
        # cat-cart: 1 / 4 = 0.25 (1 insertion)
        # bat-cart: 2 / 4 = 0.5 (2 edits)
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # diagonal
        assert abs(result[0, 1] - 1.0/3) < 1e-10
        assert abs(result[0, 2] - 0.25) < 1e-10


class TestNormalizedEditDistanceIntegration:
    """Integration tests for normalized edit distances."""
    
    def test_registry_access_sum(self):
        """Test accessing normalized_edit_sum via get_distance."""
        dist = get_distance("normalized_edit_sum", "kitten", "sitting")
        expected = 3.0 / 13
        assert abs(dist - expected) < 1e-10
    
    def test_registry_access_max(self):
        """Test accessing normalized_edit_max via get_distance."""
        dist = get_distance("normalized_edit_max", "kitten", "sitting")
        expected = 3.0 / 7
        assert abs(dist - expected) < 1e-10
    
    def test_convenience_functions(self):
        """Test the standalone convenience functions."""
        from distmeasures.structure import (
            normalized_edit_distance_sum,
            normalized_edit_distance_max
        )
        
        sum_dist = normalized_edit_distance_sum("abc", "def")
        max_dist = normalized_edit_distance_max("abc", "def")
        
        assert abs(sum_dist - 0.5) < 1e-10  # 3 / 6
        assert max_dist == 1.0  # 3 / 3
    
    def test_sum_vs_max_comparison(self):
        """Verify that max normalization >= sum normalization."""
        # For any pair, d/max(n,m) >= d/(n+m) since max <= sum
        test_pairs = [
            ("hello", "world"),
            ("abc", "abcdef"),
            ("python", "java"),
        ]
        
        from distmeasures.structure import (
            normalized_edit_distance_sum,
            normalized_edit_distance_max
        )
        
        for x, y in test_pairs:
            sum_d = normalized_edit_distance_sum(x, y)
            max_d = normalized_edit_distance_max(x, y)
            assert max_d >= sum_d, f"Failed for {x}, {y}"


# =============================================================================
# Tree Edit Distance Tests
# =============================================================================

class TestTreeEditDistance:
    """Tests for TreeEditDistance (Zhang-Shasha algorithm)."""
    
    def setup_method(self):
        self.ted = TreeEditDistance()
    
    # --- Identity and basic cases ---
    
    def test_identical_trees(self):
        """Identical trees should have distance 0."""
        tree = ("A", [("B", []), ("C", [])])
        assert self.ted.compute(tree, tree) == 0.0
    
    def test_identical_single_node(self):
        """Single identical nodes should have distance 0."""
        assert self.ted.compute(("A", []), ("A", [])) == 0.0
    
    def test_single_node_relabel(self):
        """Relabeling a single node costs 1."""
        assert self.ted.compute(("A", []), ("B", [])) == 1.0
    
    # --- Leaf operations ---
    
    def test_insert_one_leaf(self):
        """Inserting one leaf costs 1."""
        t1 = ("A", [("B", [])])
        t2 = ("A", [("B", []), ("C", [])])
        assert self.ted.compute(t1, t2) == 1.0
    
    def test_delete_one_leaf(self):
        """Deleting one leaf costs 1."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", [])])
        assert self.ted.compute(t1, t2) == 1.0
    
    def test_relabel_one_leaf(self):
        """Relabeling one leaf in a tree costs 1."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", []), ("D", [])])
        assert self.ted.compute(t1, t2) == 1.0
    
    # --- Larger trees ---
    
    def test_delete_subtree(self):
        """Deleting an entire subtree costs = number of nodes removed."""
        #   A           A
        #  / \    →    / \
        # B   C       B   C
        # |
        # D
        t1 = ("A", [("B", [("D", [])]), ("C", [])])
        t2 = ("A", [("B", []), ("C", [])])
        assert self.ted.compute(t1, t2) == 1.0  # delete D
    
    def test_insert_subtree(self):
        """Inserting a subtree costs = number of nodes added."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", [("D", []), ("E", [])]), ("C", [])])
        assert self.ted.compute(t1, t2) == 2.0  # insert D and E
    
    def test_relabel_and_insert(self):
        """Combination of relabel and insert."""
        #   A           A
        #  / \    →    / \
        # B   C       B   D
        #                 |
        #                 E
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", []), ("D", [("E", [])])])
        assert self.ted.compute(t1, t2) == 2.0  # relabel C->D, insert E
    
    def test_completely_different_trees(self):
        """Two trees with no shared labels."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("X", [("Y", []), ("Z", [])])
        # Relabel all 3 nodes: A->X, B->Y, C->Z = 3
        assert self.ted.compute(t1, t2) == 3.0
    
    def test_deeper_tree(self):
        """Test with a deeper tree structure."""
        #       A             A
        #      / \           / \
        #     B   C         B   C
        #    / \             |
        #   D   E            D
        t1 = ("A", [("B", [("D", []), ("E", [])]), ("C", [])])
        t2 = ("A", [("B", [("D", [])]), ("C", [])])
        assert self.ted.compute(t1, t2) == 1.0  # delete E
    
    # --- Dict format ---
    
    def test_dict_format(self):
        """Test with dict tree format."""
        t1 = {"label": "A", "children": [
            {"label": "B", "children": []},
            {"label": "C", "children": []}
        ]}
        t2 = {"label": "A", "children": [
            {"label": "B", "children": []},
            {"label": "D", "children": []}
        ]}
        assert self.ted.compute(t1, t2) == 1.0
    
    def test_dict_format_single_node(self):
        """Single-node dict trees."""
        t1 = {"label": "X", "children": []}
        t2 = {"label": "X", "children": []}
        assert self.ted.compute(t1, t2) == 0.0
    
    # --- Custom accessors ---
    
    def test_custom_accessors(self):
        """Test with custom tree objects and accessor functions."""
        class TreeNode:
            def __init__(self, val, kids=None):
                self.val = val
                self.kids = kids or []
        
        n1 = TreeNode("A", [TreeNode("B"), TreeNode("C")])
        n2 = TreeNode("A", [TreeNode("B"), TreeNode("D")])
        
        result = self.ted.compute(
            n1, n2,
            get_label=lambda n: n.val,
            get_children=lambda n: n.kids
        )
        assert result == 1.0
    
    # --- Custom costs ---
    
    def test_custom_insert_cost(self):
        """Custom insert cost."""
        t1 = ("A", [("B", [])])
        t2 = ("A", [("B", []), ("C", [])])
        result = self.ted.compute(t1, t2, insert_cost=3.0)
        assert result == 3.0
    
    def test_custom_delete_cost(self):
        """Custom delete cost."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", [])])
        result = self.ted.compute(t1, t2, delete_cost=2.5)
        assert result == 2.5
    
    def test_custom_substitute_cost(self):
        """Custom substitute (relabel) cost."""
        t1 = ("A", [])
        t2 = ("B", [])
        # With substitute_cost=0.5, relabel is preferred (0.5 < delete+insert=2.0)
        result = self.ted.compute(t1, t2, substitute_cost=0.5)
        assert result == 0.5
        # With substitute_cost=5.0, delete+insert is preferred (2.0 < 5.0)
        result = self.ted.compute(t1, t2, substitute_cost=5.0)
        assert result == 2.0
    
    def test_substitute_cheaper_than_delete_insert(self):
        """When substitution is cheap, prefer relabel over delete+insert."""
        t1 = ("A", [("B", [])])
        t2 = ("A", [("C", [])])
        # With default costs: relabel B->C = 1.0
        assert self.ted.compute(t1, t2) == 1.0
        # With expensive substitution, still cheaper than delete+insert (2.0)
        assert self.ted.compute(t1, t2, substitute_cost=1.5) == 1.5
        # With very expensive substitution, delete+insert is cheaper
        assert self.ted.compute(t1, t2, substitute_cost=3.0) == 2.0
    
    # --- Symmetry ---
    
    def test_symmetry(self):
        """d(T1, T2) == d(T2, T1) under equal insert/delete costs."""
        t1 = ("A", [("B", [("D", [])]), ("C", [])])
        t2 = ("X", [("Y", []), ("Z", [("W", [])])])
        assert self.ted.compute(t1, t2) == self.ted.compute(t2, t1)
    
    # --- Pairwise mode ---
    
    def test_pairwise_matrix_matches_point_to_point(self):
        """y=None over a list of trees returns the n x n matrix of pair values."""
        trees = [("A", []), ("A", [("B", [])]), ("X", [("Y", []), ("Z", [])])]
        matrix = self.ted.compute(trees)
        assert matrix.shape == (3, 3)
        assert np.all(np.diag(matrix) == 0.0)
        for i, a in enumerate(trees):
            for j, b in enumerate(trees):
                assert matrix[i, j] == self.ted.compute(a, b)
    
    def test_pairwise_rejects_a_single_tree(self):
        """A lone tree is not a collection: its first item is a label, not a tree."""
        with pytest.raises(TypeError, match="list or tuple of trees"):
            self.ted.compute(("A", []))
    
    # --- Validation errors ---
    
    def test_none_input_raises(self):
        """None input should raise TypeError."""
        with pytest.raises(TypeError, match="cannot be None"):
            self.ted.compute(None, ("A", []))
    
    def test_none_y_tree_raises(self):
        """y=None means pairwise mode, so a single tree is rejected as a collection."""
        with pytest.raises(TypeError, match="list or tuple of trees"):
            self.ted.compute(("A", []), None)
    
    def test_invalid_tree_format_raises(self):
        """Non-tree input should raise TypeError."""
        with pytest.raises(TypeError):
            self.ted.compute(123, ("A", []))
    
    def test_non_callable_accessor_raises(self):
        """Non-callable accessor should raise TypeError."""
        with pytest.raises(TypeError, match="must be callable"):
            self.ted.compute(("A", []), ("B", []), get_label="not_callable")


class TestTreeEditDistanceIntegration:
    """Integration tests for tree edit distance via the registry."""
    
    def test_registry_access(self):
        """Test access via get_distance."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", []), ("D", [])])
        result = get_distance("tree_edit", t1, t2)
        assert result == 1.0
    
    def test_convenience_function(self):
        """Test the tree_edit_distance convenience function."""
        t1 = ("A", [("B", []), ("C", [])])
        t2 = ("A", [("B", []), ("D", [("E", [])])])
        result = tree_edit_distance(t1, t2)
        assert result == 2.0
    
    def test_consistency_with_edit_distance_on_chains(self):
        """
        A chain tree (linear path) should give the same result as
        sequence edit distance on the labels.
        """
        # Chain: A -> B -> C  vs  A -> B -> D
        chain1 = ("A", [("B", [("C", [])])])
        chain2 = ("A", [("B", [("D", [])])])
        
        # Tree distance: relabel C -> D = 1
        ted_result = tree_edit_distance(chain1, chain2)
        
        # Sequence distance: [A, B, C] vs [A, B, D] = 1 substitution
        from distmeasures.structure import edit_distance as seq_ed
        sed_result = seq_ed(["A", "B", "C"], ["A", "B", "D"])
        
        assert ted_result == sed_result == 1.0


# =============================================================================
# Graph Edit Distance Tests
# =============================================================================

class TestGraphEditDistance:
    """Tests for GraphEditDistance (Riesen-Bunke bipartite approximation)."""
    
    def setup_method(self):
        self.ged = GraphEditDistance()
    
    # --- Identity and basic cases ---
    
    def test_identical_graphs(self):
        """Identical graphs should have distance 0."""
        g = {"A": ["B"], "B": ["A"]}
        assert self.ged.compute(g, g) == 0.0
    
    def test_identical_single_node(self):
        """Single identical nodes should have distance 0."""
        g = {"A": []}
        assert self.ged.compute(g, g) == 0.0
    
    def test_single_node_relabel(self):
        """Relabeling a single isolated node costs substitute_cost."""
        g1 = {"A": []}
        g2 = {"B": []}
        assert self.ged.compute(g1, g2) == 1.0
    
    # --- Node operations ---
    
    def test_insert_isolated_node(self):
        """Inserting an isolated node costs insert_cost."""
        g1 = {"A": []}
        g2 = {"A": [], "B": []}
        assert self.ged.compute(g1, g2) == 1.0
    
    def test_delete_isolated_node(self):
        """Deleting an isolated node costs delete_cost."""
        g1 = {"A": [], "B": []}
        g2 = {"A": []}
        assert self.ged.compute(g1, g2) == 1.0
    
    # --- Graphs with edges ---
    
    def test_identical_triangle(self):
        """Identical triangle graph has distance 0."""
        g = {"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]}
        assert self.ged.compute(g, g) == 0.0
    
    def test_relabel_in_edge_graph(self):
        """Relabeling one node in a graph with edges."""
        g1 = {"A": ["B"], "B": ["A"]}
        g2 = {"A": ["C"], "C": ["A"]}
        # Relabel B -> C, edge structure stays the same
        assert self.ged.compute(g1, g2) == 1.0
    
    # --- Nodes+edges dict format ---
    
    def test_nodes_edges_format(self):
        """Test with nodes+edges dict format."""
        g1 = {"nodes": ["A", "B"], "edges": [("A", "B")]}
        g2 = {"nodes": ["A", "C"], "edges": [("A", "C")]}
        assert self.ged.compute(g1, g2) == 1.0  # relabel B -> C
    
    def test_nodes_edges_insert_node(self):
        """Insert isolated node in nodes+edges format."""
        g1 = {"nodes": ["A"], "edges": []}
        g2 = {"nodes": ["A", "B"], "edges": []}
        assert self.ged.compute(g1, g2) == 1.0
    
    # --- Custom accessors ---
    
    def test_custom_accessors(self):
        """Test with custom graph objects and accessor functions."""
        class MyGraph:
            def __init__(self, nodes, edges):
                self.nodes = nodes
                self.edges = edges
        
        g1 = MyGraph(["A", "B"], [("A", "B")])
        g2 = MyGraph(["A", "B"], [("A", "B")])
        
        result = self.ged.compute(
            g1, g2,
            get_nodes=lambda g: g.nodes,
            get_edges=lambda g: g.edges,
            get_node_label=lambda g, n: n
        )
        assert result == 0.0
    
    # --- Custom costs ---
    
    def test_custom_insert_cost(self):
        """Custom node insert cost."""
        g1 = {"A": []}
        g2 = {"A": [], "B": []}
        result = self.ged.compute(g1, g2, insert_cost=5.0)
        assert result == 5.0
    
    def test_custom_delete_cost(self):
        """Custom node delete cost."""
        g1 = {"A": [], "B": []}
        g2 = {"A": []}
        result = self.ged.compute(g1, g2, delete_cost=3.0)
        assert result == 3.0
    
    def test_custom_substitute_cost(self):
        """Custom node substitute cost."""
        g1 = {"A": []}
        g2 = {"B": []}
        result = self.ged.compute(g1, g2, substitute_cost=2.5)
        # With substitute=2.5 vs delete+insert=2.0, algorithm picks cheaper
        assert result == 2.0
    
    def test_custom_edge_cost(self):
        """Custom edge cost affects total when edges differ."""
        g1 = {"A": ["B"], "B": ["A"]}
        g2 = {"A": [], "B": []}
        # Remove edge A-B, node labels match. Edge cost = edge_cost per edge
        result = self.ged.compute(g1, g2, edge_cost=2.0)
        assert result > 0.0  # Should reflect edge removal cost
    
    # --- Empty graphs ---
    
    def test_empty_graphs(self):
        """Two empty graphs have distance 0."""
        g1 = {"nodes": [], "edges": []}
        g2 = {"nodes": [], "edges": []}
        assert self.ged.compute(g1, g2) == 0.0
    
    def test_empty_vs_nonempty(self):
        """Empty vs non-empty graph: insert all nodes + edges."""
        g1 = {"nodes": [], "edges": []}
        g2 = {"nodes": ["A", "B"], "edges": [("A", "B")]}
        # Insert 2 nodes + 1 edge = 3.0
        assert self.ged.compute(g1, g2) == 3.0
    
    # --- Symmetry ---
    
    def test_symmetry(self):
        """d(G1, G2) == d(G2, G1) under equal insert/delete costs."""
        g1 = {"A": ["B"], "B": ["A"]}
        g2 = {"X": ["Y", "Z"], "Y": ["X"], "Z": ["X"]}
        assert self.ged.compute(g1, g2) == self.ged.compute(g2, g1)
    
    # --- Non-negativity ---
    
    def test_non_negative(self):
        """Distance should always be non-negative."""
        g1 = {"A": ["B", "C"], "B": ["A"], "C": ["A"]}
        g2 = {"X": []}
        assert self.ged.compute(g1, g2) >= 0.0
    
    # --- Pairwise mode ---
    
    def test_pairwise_matrix_matches_point_to_point(self):
        """y=None over a list of graphs returns the n x n matrix of pair values."""
        graphs = [{"A": []}, {"A": ["B"], "B": ["A"]}, {"X": ["Y", "Z"], "Y": ["X"], "Z": ["X"]}]
        matrix = self.ged.compute(graphs)
        assert matrix.shape == (3, 3)
        assert np.all(np.diag(matrix) == 0.0)
        np.testing.assert_array_equal(matrix, matrix.T)
        for i, a in enumerate(graphs):
            for j, b in enumerate(graphs):
                assert matrix[i, j] == self.ged.compute(a, b)
    
    def test_pairwise_rejects_a_single_graph(self):
        """A lone graph dict is not a collection of graphs."""
        with pytest.raises(TypeError, match="list or tuple of graphs"):
            self.ged.compute({"A": []})
    
    # --- Validation errors ---
    
    def test_none_input_raises(self):
        """None input should raise TypeError."""
        with pytest.raises(TypeError, match="cannot be None"):
            self.ged.compute(None, {"A": []})
    
    def test_invalid_graph_format_raises(self):
        """Non-dict input (without accessors) should raise TypeError."""
        with pytest.raises(TypeError):
            self.ged.compute(123, {"A": []})
    
    def test_non_callable_accessor_raises(self):
        """Non-callable accessor should raise TypeError."""
        with pytest.raises(TypeError, match="must be callable"):
            self.ged.compute({"A": []}, {"B": []}, get_nodes="not_callable")


class TestGraphEditDistanceIntegration:
    """Integration tests for graph edit distance via the registry."""
    
    def test_registry_access(self):
        """Test access via get_distance."""
        g1 = {"A": ["B"], "B": ["A"]}
        g2 = {"A": ["C"], "C": ["A"]}
        result = get_distance("graph_edit", g1, g2)
        assert result == 1.0
    
    def test_convenience_function(self):
        """Test the graph_edit_distance convenience function."""
        g1 = {"A": []}
        g2 = {"A": [], "B": []}
        result = graph_edit_distance(g1, g2)
        assert result == 1.0
    
    def test_approximation_is_upper_bound(self):
        """
        For simple cases where exact GED is known,
        the approximation should be >= exact.
        """
        # Single relabel: exact = 1 
        g1 = {"A": []}
        g2 = {"B": []}
        assert graph_edit_distance(g1, g2) >= 1.0
        
        # Insert node: exact = 1
        g1 = {"A": []}
        g2 = {"A": [], "B": []}
        assert graph_edit_distance(g1, g2) >= 1.0


# =============================================================================
# Damerau–Levenshtein Distance Tests
# =============================================================================

class TestDamerauLevenshteinBasic:
    """Basic functional tests for Damerau–Levenshtein Distance (OSA variant)."""

    def setup_method(self):
        self.dl = DamerauLevenshteinDistance()

    @pytest.mark.parametrize("x,y,expected", [
        ("ca", "ac", 1.0),          # single transposition
        ("ab", "ba", 1.0),          # single transposition
        ("kitten", "sitting", 3.0), # no transpositions involved
        ("hello", "hallo", 1.0),    # substitution
        ("abc", "abc", 0.0),        # identical
        ("", "", 0.0),              # both empty
        ("a", "", 1.0),             # delete
        ("", "a", 1.0),             # insert
        ("abc", "", 3.0),           # delete all
        ("", "abc", 3.0),           # insert all
        ("abc", "cba", 2.0),        # two transpositions (non-overlapping)
    ])
    def test_string_distance(self, x, y, expected):
        """Test DL distance on simple strings."""
        result = self.dl.compute(x, y)
        assert result == expected

    def test_transposition_vs_two_edits(self):
        """Transposition must cost less than delete+insert for adjacent swap."""
        # "ab" -> "ba": 1 transposition vs 2 ops (del+ins)
        assert self.dl.compute("ab", "ba") == 1.0
        assert self.dl.compute("ab", "ba") < self.dl.compute("ab", "ba",
                                                               transpose_cost=999.0)

    def test_transposition_not_applied_non_adjacent(self):
        """Non-adjacent swaps require more than one transposition."""
        # "abc" -> "cba": a<->c are not adjacent, requires 2 ops
        assert self.dl.compute("abc", "cba") == 2.0

    def test_list_input(self, sample_sequences):
        """Test DL distance on lists of symbols."""
        result = self.dl.compute(sample_sequences['list1'], sample_sequences['list2'])
        assert result == 2.0

    def test_numeric_list(self, sample_sequences):
        """Test DL distance on lists of numbers."""
        result = self.dl.compute(sample_sequences['num_list1'], sample_sequences['num_list2'])
        assert result == 1.0

    def test_return_type(self):
        """Ensure return type is float."""
        result = self.dl.compute("abc", "bac")
        assert isinstance(result, float)

    def test_dl_leq_edit_distance(self):
        """DL distance <= edit distance (transpositions are additional ops)."""
        ed = EditDistance()
        pairs = [("ca", "ac"), ("martha", "marhta"), ("abc", "bac")]
        for x, y in pairs:
            assert self.dl.compute(x, y) <= ed.compute(x, y)


class TestDamerauLevenshteinCosts:
    """Tests for custom operation costs in Damerau–Levenshtein."""

    def setup_method(self):
        self.dl = DamerauLevenshteinDistance()

    def test_custom_transpose_cost(self):
        """Transposition cost is used for adjacent swaps."""
        assert self.dl.compute("ab", "ba", transpose_cost=0.5) == 0.5
        assert self.dl.compute("ab", "ba", transpose_cost=2.0) == 2.0

    def test_high_transpose_cost_falls_back_to_sub_or_indel(self):
        """When transpose is expensive, substitution or del+ins is chosen instead."""
        # "ab" -> "ba": transpose=10 vs del+ins=2 → should pick del+ins
        result = self.dl.compute("ab", "ba", transpose_cost=10.0,
                                 insert_cost=1.0, delete_cost=1.0)
        assert result == 2.0

    def test_custom_delete_cost(self):
        assert self.dl.compute("abc", "ac", delete_cost=0.5) == 0.5
        assert self.dl.compute("abc", "ac", delete_cost=3.0) == 3.0

    def test_custom_insert_cost(self):
        assert self.dl.compute("a", "ab", insert_cost=0.5) == 0.5
        assert self.dl.compute("a", "ab", insert_cost=2.0) == 2.0

    def test_custom_substitute_cost(self):
        assert self.dl.compute("a", "b", substitute_cost=0.1) == 0.1
        assert self.dl.compute("a", "b", substitute_cost=3.0) == 2.0

    def test_zero_transpose_cost(self):
        """Zero transposition cost means adjacent swaps are free."""
        assert self.dl.compute("ab", "ba", transpose_cost=0.0) == 0.0


class TestDamerauLevenshteinPairwise:
    """Tests for pairwise DL distance computation."""

    def setup_method(self):
        self.dl = DamerauLevenshteinDistance()

    def test_pairwise_shape(self, sample_sequences):
        """Pairwise result has correct shape."""
        words = sample_sequences['pairwise_words']
        result = self.dl.compute(words)
        assert result.shape == (3, 3)

    def test_pairwise_diagonal_zeros(self, sample_sequences):
        """Diagonal of pairwise matrix is zero."""
        result = self.dl.compute(sample_sequences['pairwise_words'])
        np.testing.assert_array_equal(np.diag(result), [0.0, 0.0, 0.0])

    def test_pairwise_symmetric(self, sample_sequences):
        """Pairwise matrix is symmetric under equal costs."""
        result = self.dl.compute(sample_sequences['pairwise_mixed'])
        np.testing.assert_array_almost_equal(result, result.T)

    def test_pairwise_values(self):
        """Verify specific pairwise DL values."""
        # "abc"<->"bac": 1 transposition
        # "abc"<->"bca": 2 ops
        # "bac"<->"bca": 1 transposition
        words = ["abc", "bac", "bca"]
        result = self.dl.compute(words)
        assert result[0, 1] == 1.0
        assert result[1, 2] == 1.0
        assert result[0, 2] == 2.0

    def test_pairwise_asymmetric_costs(self):
        """Pairwise with asymmetric insert/delete costs."""
        seqs = ["a", "aa"]
        result = self.dl.compute(seqs, insert_cost=1.0, delete_cost=5.0)
        assert result[0, 1] == 1.0  # insert: cost 1.0
        assert result[1, 0] == 5.0  # delete: cost 5.0


class TestDamerauLevenshteinValidation:
    """Input validation tests for Damerau–Levenshtein."""

    def setup_method(self):
        self.dl = DamerauLevenshteinDistance()

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            self.dl.compute(123, "abc")
        with pytest.raises(TypeError):
            self.dl.compute("abc", None)

    def test_single_char_sequences(self):
        assert self.dl.compute("a", "a") == 0.0
        assert self.dl.compute("a", "b") == 1.0


class TestDamerauLevenshteinIntegration:
    """Integration tests for Damerau–Levenshtein."""

    def test_registry_access(self):
        dist = get_distance("damerau_levenshtein", "ca", "ac")
        assert dist == 1.0

    def test_registry_with_kwargs(self):
        dist = get_distance("damerau_levenshtein", "ab", "ba", transpose_cost=0.5)
        assert dist == 0.5

    def test_convenience_function(self):
        assert damerau_levenshtein_distance("ab", "ba") == 1.0
        assert damerau_levenshtein_distance("abc", "abc") == 0.0

    def test_unicode_strings(self):
        assert self.dl.compute("café", "acfé") == 1.0  # transposition

    def setup_method(self):
        self.dl = DamerauLevenshteinDistance()


# =============================================================================
# LCS Distance Tests
# =============================================================================

class TestLCSDistanceBasic:
    """Basic functional tests for LCS Distance."""

    def setup_method(self):
        self.lcs = LCSDistance()

    @pytest.mark.parametrize("x,y,expected", [
        ("ABCBDAB", "BDCAB", 4.0),   # LCS=4: |7|+|5|-2*4=4
        ("abc", "abc", 0.0),          # identical: LCS=3
        ("", "", 0.0),                # both empty
        ("abc", "", 3.0),             # LCS=0: 3+0-0=3
        ("", "abc", 3.0),             # LCS=0: 0+3-0=3
        ("abc", "xyz", 6.0),          # disjoint: LCS=0
        ("ABCD", "ACBD", 2.0),        # LCS=3: 4+4-2*3=2
        ("a", "b", 2.0),              # LCS=0: 1+1-0=2
        ("a", "a", 0.0),              # LCS=1
    ])
    def test_string_distance(self, x, y, expected):
        """Test LCS distance on strings."""
        result = self.lcs.compute(x, y)
        assert result == expected

    def test_list_input(self, sample_sequences):
        """Test LCS on list inputs."""
        result = self.lcs.compute(["A", "C", "G", "T"], ["A", "T", "G", "C"])
        # LCS("ACGT","ATGC"): A matches A, then LCS("CGT","TGC")=2 ("GC") → LCS=2
        # d = 4+4 - 2*2 = 4
        assert result == 4.0

    def test_numeric_list(self, sample_sequences):
        """Test LCS on numeric lists."""
        # [1,2,3] vs [1,3,3]: LCS=[1,3] len=2, d=3+3-4=2
        result = self.lcs.compute([1, 2, 3], [1, 3, 3])
        assert result == 2.0

    def test_return_type(self):
        assert isinstance(self.lcs.compute("abc", "def"), float)

    def test_lcs_geq_edit_distance(self):
        """LCS distance >= edit distance (no substitutions in LCS path)."""
        ed = EditDistance()
        pairs = [("hello", "world"), ("abc", "axc"), ("cat", "car")]
        for x, y in pairs:
            assert self.lcs.compute(x, y) >= ed.compute(x, y)

    def test_symmetry(self):
        """LCS distance is symmetric."""
        pairs = [("hello", "world"), ("ABCBDAB", "BDCAB"), ("abc", "xyz")]
        for x, y in pairs:
            assert self.lcs.compute(x, y) == self.lcs.compute(y, x)


class TestLCSLength:
    """Tests for the lcs_length helper method."""

    def setup_method(self):
        self.lcs = LCSDistance()

    @pytest.mark.parametrize("x,y,expected", [
        ("ABCBDAB", "BDCAB", 4),
        ("abc", "abc", 3),
        ("abc", "xyz", 0),
        ("", "abc", 0),
        ("", "", 0),
        ("AGCAT", "GAC", 2),
    ])
    def test_lcs_length_values(self, x, y, expected):
        assert self.lcs.lcs_length(x, y) == expected

    def test_lcs_length_return_type(self):
        assert isinstance(self.lcs.lcs_length("abc", "ac"), int)

    def test_lcs_length_consistent_with_distance(self):
        """d = |x| + |y| - 2 * LCS."""
        pairs = [("ABCBDAB", "BDCAB"), ("color", "colour"), ("python", "typhon")]
        for x, y in pairs:
            lcs_len = self.lcs.lcs_length(x, y)
            expected_dist = len(x) + len(y) - 2 * lcs_len
            assert self.lcs.compute(x, y) == float(expected_dist)


class TestLCSDistancePairwise:
    """Tests for pairwise LCS distance computation."""

    def setup_method(self):
        self.lcs = LCSDistance()

    def test_pairwise_shape(self, sample_sequences):
        result = self.lcs.compute(sample_sequences['pairwise_words'])
        assert result.shape == (3, 3)

    def test_pairwise_diagonal_zeros(self, sample_sequences):
        result = self.lcs.compute(sample_sequences['pairwise_words'])
        np.testing.assert_array_equal(np.diag(result), [0.0, 0.0, 0.0])

    def test_pairwise_symmetric(self, sample_sequences):
        result = self.lcs.compute(sample_sequences['pairwise_similar'])
        np.testing.assert_array_almost_equal(result, result.T)

    def test_pairwise_values(self):
        # "cat"/"bat": LCS="at"(2), d=3+3-4=2
        # "cat"/"cart": LCS="cat"(3), d=3+4-6=1
        # "bat"/"cart": LCS="at"(2) or "bt"? LCS=2, d=3+4-4=3
        words = ["cat", "bat", "cart"]
        result = self.lcs.compute(words)
        assert result[0, 1] == 2.0
        assert result[0, 2] == 1.0
        assert result[1, 2] == 3.0


class TestLCSDistanceValidation:
    """Validation tests for LCS Distance."""

    def setup_method(self):
        self.lcs = LCSDistance()

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            self.lcs.compute(42, "abc")
        with pytest.raises(TypeError):
            self.lcs.compute("abc", None)

    def test_empty_pairwise_raises(self):
        with pytest.raises(ValueError):
            self.lcs.compute([])


class TestLCSDistanceIntegration:
    """Integration tests for LCS Distance."""

    def test_registry_access(self):
        dist = get_distance("lcs", "ABCBDAB", "BDCAB")
        assert dist == 4.0

    def test_convenience_function(self):
        assert lcs_distance("abc", "abc") == 0.0
        assert lcs_distance("abc", "xyz") == 6.0

    def test_long_sequences(self):
        s1 = "ab" * 500
        s2 = "ab" * 499 + "ac"
        result = lcs_distance(s1, s2)
        assert result >= 0.0


# =============================================================================
# Smith–Waterman Similarity Tests
# =============================================================================

class TestSmithWatermanBasic:
    """Basic functional tests for Smith–Waterman Similarity."""

    def setup_method(self):
        self.sw = SmithWatermanSimilarity()

    @pytest.mark.parametrize("x,y,expected", [
        ("ACGT", "ACGT", 4.0),    # identical: 4 matches
        ("", "ACGT", 0.0),        # empty x
        ("ACGT", "", 0.0),        # empty y
        ("", "", 0.0),            # both empty
        ("AAAA", "TTTT", 0.0),    # no matches, scores clamped to 0
    ])
    def test_basic_scores(self, x, y, expected):
        """Test SW scores for edge and simple cases."""
        result = self.sw.compute(x, y)
        assert result == expected

    def test_local_alignment_dna(self, sample_sequences):
        """Test classic DNA local alignment example."""
        # ACACACTA vs AGCACACA → best local alignment scores 6
        result = self.sw.compute(sample_sequences['dna1'], sample_sequences['dna2'])
        assert result == 5.0

    def test_result_nonnegative(self):
        """SW score is always non-negative."""
        pairs = [("abc", "xyz"), ("hello", "world"), ("AAA", "TTT")]
        for x, y in pairs:
            assert self.sw.compute(x, y) >= 0.0

    def test_identical_score_equals_length(self):
        """Identical sequences score = length (all matches, default +1)."""
        for s in ["ACGT", "hello", "python"]:
            assert self.sw.compute(s, s) == float(len(s))

    def test_return_type(self):
        assert isinstance(self.sw.compute("abc", "abc"), float)

    def test_list_input(self):
        """Test SW with list inputs."""
        result = self.sw.compute(["A", "C", "G", "T"], ["A", "C", "G", "T"])
        assert result == 4.0

    def test_partial_match(self):
        """SW finds best local region, ignoring unmatched flanks."""
        # "XXXACGTYYY" vs "ACGT" → best region is "ACGT" scoring 4
        result = self.sw.compute("XXXACGTYYY", "ACGT")
        assert result == 4.0


class TestSmithWatermanScoring:
    """Tests for custom scoring functions and gap penalties."""

    def setup_method(self):
        self.sw = SmithWatermanSimilarity()

    def test_custom_match_score(self):
        """Custom scoring function is applied correctly."""
        double_match = lambda a, b: 2.0 if a == b else -1.0
        result = self.sw.compute("ACGT", "ACGT", scoring_fn=double_match)
        assert result == 8.0  # 4 matches * 2.0

    def test_high_gap_penalty_discourages_gaps(self):
        """High gap penalty should lower score for gapped alignments."""
        low_gap = self.sw.compute("ACGT", "AGT", gap_penalty=0.1)
        high_gap = self.sw.compute("ACGT", "AGT", gap_penalty=10.0)
        assert high_gap <= low_gap

    def test_zero_gap_penalty(self):
        """Zero gap penalty allows free gaps."""
        result = self.sw.compute("ACGT", "AT", gap_penalty=0.0)
        assert result >= 2.0  # at least matches A and T

    def test_negative_gap_penalty_raises(self):
        """Negative gap penalty is invalid."""
        with pytest.raises(ValueError):
            self.sw.compute("ACGT", "ACGT", gap_penalty=-1.0)

    def test_all_mismatch_scoring(self):
        """All-mismatch scoring function → score of 0."""
        always_miss = lambda a, b: -1.0
        result = self.sw.compute("ACGT", "ACGT", scoring_fn=always_miss)
        assert result == 0.0


class TestSmithWatermanPairwise:
    """Tests for pairwise SW similarity computation."""

    def setup_method(self):
        self.sw = SmithWatermanSimilarity()

    def test_pairwise_shape(self, sample_sequences):
        result = self.sw.compute(sample_sequences['pairwise_words'])
        assert result.shape == (3, 3)

    def test_pairwise_diagonal_equals_self_score(self, sample_sequences):
        """Diagonal entries equal self-alignment score = sequence length."""
        words = sample_sequences['pairwise_words']
        result = self.sw.compute(words)
        for i, w in enumerate(words):
            assert result[i, i] == float(len(w))

    def test_pairwise_nonnegative(self, sample_sequences):
        """All pairwise scores are non-negative."""
        result = self.sw.compute(sample_sequences['pairwise_names'])
        assert np.all(result >= 0.0)

    def test_pairwise_symmetric_default(self, sample_sequences):
        """Default symmetric scoring → symmetric matrix."""
        result = self.sw.compute(sample_sequences['pairwise_words'])
        np.testing.assert_array_almost_equal(result, result.T)


class TestSmithWatermanValidation:
    """Validation tests for Smith–Waterman."""

    def setup_method(self):
        self.sw = SmithWatermanSimilarity()

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            self.sw.compute(123, "abc")
        with pytest.raises(TypeError):
            self.sw.compute("abc", None)

    def test_empty_pairwise_raises(self):
        with pytest.raises(ValueError):
            self.sw.compute([])


class TestSmithWatermanIntegration:
    """Integration tests for Smith–Waterman."""

    def test_registry_access(self):
        dist = get_distance("smith_waterman", "ACGT", "ACGT")
        assert dist == 4.0

    def test_convenience_function(self):
        assert smith_waterman_similarity("ACGT", "ACGT") == 4.0
        assert smith_waterman_similarity("AAAA", "TTTT") == 0.0

    def test_long_sequences(self):
        s1 = "ACGT" * 250
        s2 = "ACGT" * 250
        result = smith_waterman_similarity(s1, s2)
        assert result == float(len(s1))


# =============================================================================
# Jaro Similarity Tests
# =============================================================================

class TestJaroSimilarityBasic:
    """Basic functional tests for Jaro Similarity."""

    def setup_method(self):
        self.jaro = JaroSimilarity()

    @pytest.mark.parametrize("x,y,expected", [
        ("MARTHA", "MARHTA", 0.9444444444444445),
        ("DIXON", "DICKSONX", 0.7666666666666666),
        ("JELLYFISH", "SMELLYFISH", 0.8962962962962964),
        ("abc", "abc", 1.0),
        ("", "", 1.0),
        ("abc", "", 0.0),
        ("", "abc", 0.0),
        ("abc", "xyz", 0.0),
        ("a", "a", 1.0),
        ("a", "b", 0.0),
    ])
    def test_string_similarity(self, x, y, expected):
        """Test Jaro similarity on known string pairs."""
        result = self.jaro.compute(x, y)
        assert abs(result - expected) < 1e-10

    def test_range_zero_to_one(self):
        """Jaro similarity is always in [0, 1]."""
        pairs = [("hello", "world"), ("abc", "bca"), ("python", "java"), ("a", "aaaa")]
        for x, y in pairs:
            result = self.jaro.compute(x, y)
            assert 0.0 <= result <= 1.0

    def test_symmetry(self):
        """Jaro similarity is symmetric."""
        pairs = [("MARTHA", "MARHTA"), ("hello", "world"), ("abc", "bca")]
        for x, y in pairs:
            assert abs(self.jaro.compute(x, y) - self.jaro.compute(y, x)) < 1e-10

    def test_identical_score_is_one(self):
        """Identical strings always score 1.0."""
        for s in ["hello", "MARTHA", "a", "python3"]:
            assert self.jaro.compute(s, s) == 1.0

    def test_return_type(self):
        assert isinstance(self.jaro.compute("abc", "abc"), float)

    def test_list_input(self):
        """Test Jaro with list inputs."""
        # Same characters as MARTHA/MARHTA
        x = list("MARTHA")
        y = list("MARHTA")
        result = self.jaro.compute(x, y)
        assert abs(result - 0.9444444444444445) < 1e-10

    def test_single_char_match(self):
        """Single character strings: match if equal."""
        assert self.jaro.compute("a", "a") == 1.0
        assert self.jaro.compute("a", "b") == 0.0

    def test_no_matches_in_window(self):
        """Characters outside matching window are not matched."""
        # "a" vs "   a" (3 spaces then a): window = max(1,4)//2 - 1 = 0
        # 'a' at idx 0 in x, 'a' at idx 3 in y: |0-3|=3 > 0 → no match
        result = self.jaro.compute("a", "   a")
        assert result == 0.0


class TestJaroSimilarityPairwise:
    """Tests for pairwise Jaro similarity computation."""

    def setup_method(self):
        self.jaro = JaroSimilarity()

    def test_pairwise_shape(self, sample_sequences):
        result = self.jaro.compute(sample_sequences['pairwise_words'])
        assert result.shape == (3, 3)

    def test_pairwise_diagonal_ones(self, sample_sequences):
        """Diagonal of pairwise matrix is 1.0."""
        result = self.jaro.compute(sample_sequences['pairwise_words'])
        np.testing.assert_array_almost_equal(np.diag(result), [1.0, 1.0, 1.0])

    def test_pairwise_symmetric(self, sample_sequences):
        result = self.jaro.compute(sample_sequences['pairwise_names'])
        np.testing.assert_array_almost_equal(result, result.T)

    def test_pairwise_range(self, sample_sequences):
        """All values in [0, 1]."""
        result = self.jaro.compute(sample_sequences['pairwise_names'])
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_pairwise_values(self):
        """Verify specific pairwise Jaro values."""
        result = self.jaro.compute(["MARTHA", "MARHTA"])
        assert abs(result[0, 1] - 0.9444444444444445) < 1e-10
        assert abs(result[1, 0] - 0.9444444444444445) < 1e-10


class TestJaroSimilarityValidation:
    """Validation tests for Jaro Similarity."""

    def setup_method(self):
        self.jaro = JaroSimilarity()

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            self.jaro.compute(123, "abc")
        with pytest.raises(TypeError):
            self.jaro.compute("abc", None)

    def test_empty_pairwise_raises(self):
        with pytest.raises(ValueError):
            self.jaro.compute([])


class TestJaroSimilarityIntegration:
    """Integration tests for Jaro Similarity."""

    def test_registry_access(self):
        result = get_distance("jaro", "MARTHA", "MARHTA")
        assert abs(result - 0.9444444444444445) < 1e-10

    def test_convenience_function(self):
        assert jaro_similarity("abc", "abc") == 1.0
        assert jaro_similarity("", "") == 1.0
        assert jaro_similarity("abc", "xyz") == 0.0

    def test_consistency_with_class(self):
        jaro = JaroSimilarity()
        pairs = [("MARTHA", "MARHTA"), ("DIXON", "DICKSONX"), ("hello", "world")]
        for x, y in pairs:
            assert abs(jaro_similarity(x, y) - jaro.compute(x, y)) < 1e-10


# =============================================================================
# Jaro–Winkler Similarity Tests
# =============================================================================

class TestJaroWinklerSimilarityBasic:
    """Basic functional tests for Jaro–Winkler Similarity."""

    def setup_method(self):
        self.jw = JaroWinklerSimilarity()

    @pytest.mark.parametrize("x,y,expected", [
        ("MARTHA", "MARHTA", 0.9611111111111111),
        ("DIXON", "DICKSONX", 0.8133333333333332),
        ("JELLYFISH", "SMELLYFISH", 0.8962962962962964),  # no common prefix → equals Jaro
        ("abc", "abc", 1.0),
        ("", "", 1.0),
        ("abc", "", 0.0),
        ("", "abc", 0.0),
        ("abc", "xyz", 0.0),  # J=0 → JW=0
    ])
    def test_string_similarity(self, x, y, expected):
        """Test JW similarity on known string pairs."""
        result = self.jw.compute(x, y)
        assert abs(result - expected) < 1e-10

    def test_jw_geq_jaro(self):
        """JW >= Jaro always (prefix bonus is non-negative)."""
        jaro = JaroSimilarity()
        pairs = [("MARTHA", "MARHTA"), ("DIXON", "DICKSONX"), ("hello", "hxllo")]
        for x, y in pairs:
            assert self.jw.compute(x, y) >= jaro.compute(x, y) - 1e-10

    def test_no_common_prefix_equals_jaro(self):
        """When no common prefix, JW == Jaro."""
        jaro = JaroSimilarity()
        # "JELLYFISH" vs "SMELLYFISH": first chars J≠S → no common prefix
        x, y = "JELLYFISH", "SMELLYFISH"
        assert abs(self.jw.compute(x, y) - jaro.compute(x, y)) < 1e-10

    def test_prefix_capped_at_four(self):
        """Common prefix contributes at most 4 characters."""
        # "abcdefg" vs "abcdefh": common prefix length 6, but capped at 4
        # ℓ=4, J should be close to 1.0
        result_long_prefix = self.jw.compute("abcdefg", "abcdefh")
        result_four_prefix = self.jw.compute("abcdxxx", "abcdyyy")
        # Both have the same effective prefix contribution (ℓ=4)
        # Check result_long_prefix uses ℓ=4 not ℓ=6 (would be higher if uncapped)
        j_long = JaroSimilarity().compute("abcdefg", "abcdefh")
        j_four = JaroSimilarity().compute("abcdxxx", "abcdyyy")
        expected_long = j_long + 4 * 0.1 * (1 - j_long)
        expected_four = j_four + 4 * 0.1 * (1 - j_four)
        assert abs(result_long_prefix - expected_long) < 1e-10
        assert abs(result_four_prefix - expected_four) < 1e-10

    def test_range_zero_to_one(self):
        """JW is always in [0, 1]."""
        pairs = [("hello", "world"), ("abc", "bca"), ("MARTHA", "MARHTA")]
        for x, y in pairs:
            result = self.jw.compute(x, y)
            assert 0.0 <= result <= 1.0

    def test_symmetry(self):
        """JW similarity is symmetric."""
        pairs = [("MARTHA", "MARHTA"), ("hello", "world"), ("abc", "abd")]
        for x, y in pairs:
            assert abs(self.jw.compute(x, y) - self.jw.compute(y, x)) < 1e-10

    def test_identical_score_is_one(self):
        for s in ["hello", "MARTHA", "a", "python3"]:
            assert self.jw.compute(s, s) == 1.0

    def test_return_type(self):
        assert isinstance(self.jw.compute("abc", "abd"), float)

    def test_list_input(self):
        """Test JW with list inputs."""
        x = list("MARTHA")
        y = list("MARHTA")
        result = self.jw.compute(x, y)
        assert abs(result - 0.9611111111111111) < 1e-10


class TestJaroWinklerScalingFactor:
    """Tests for the prefix scaling factor p."""

    def setup_method(self):
        self.jw = JaroWinklerSimilarity()

    def test_custom_p_value(self):
        """Custom p scales the prefix bonus."""
        r_01 = self.jw.compute("MARTHA", "MARHTA", p=0.1)
        r_005 = self.jw.compute("MARTHA", "MARHTA", p=0.05)
        # Smaller p → smaller bonus → lower score
        assert r_01 >= r_005

    def test_p_zero_equals_jaro(self):
        """p=0 disables prefix bonus → equals Jaro."""
        jaro = JaroSimilarity()
        pairs = [("MARTHA", "MARHTA"), ("DIXON", "DICKSONX")]
        for x, y in pairs:
            assert abs(self.jw.compute(x, y, p=0.0) - jaro.compute(x, y)) < 1e-10

    def test_p_025_boundary(self):
        """p=0.25 is the maximum valid value."""
        result = self.jw.compute("MARTHA", "MARHTA", p=0.25)
        assert 0.0 <= result <= 1.0

    def test_p_exceeds_025_raises(self):
        """p > 0.25 raises ValueError."""
        with pytest.raises(ValueError):
            self.jw.compute("MARTHA", "MARHTA", p=0.26)
        with pytest.raises(ValueError):
            self.jw.compute("MARTHA", "MARHTA", p=1.0)

    def test_increasing_p_increases_score(self):
        """Higher p → higher score (for strings with common prefix and J > 0)."""
        x, y = "MARTHA", "MARHTA"
        scores = [self.jw.compute(x, y, p=v) for v in [0.0, 0.05, 0.1, 0.2, 0.25]]
        assert scores == sorted(scores)


class TestJaroWinklerPairwise:
    """Tests for pairwise JW similarity computation."""

    def setup_method(self):
        self.jw = JaroWinklerSimilarity()

    def test_pairwise_shape(self, sample_sequences):
        result = self.jw.compute(sample_sequences['pairwise_words'])
        assert result.shape == (3, 3)

    def test_pairwise_diagonal_ones(self, sample_sequences):
        result = self.jw.compute(sample_sequences['pairwise_words'])
        np.testing.assert_array_almost_equal(np.diag(result), [1.0, 1.0, 1.0])

    def test_pairwise_symmetric(self, sample_sequences):
        result = self.jw.compute(sample_sequences['pairwise_names'])
        np.testing.assert_array_almost_equal(result, result.T)

    def test_pairwise_range(self, sample_sequences):
        result = self.jw.compute(sample_sequences['pairwise_names'])
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_pairwise_geq_jaro_pairwise(self, sample_sequences):
        """JW pairwise >= Jaro pairwise element-wise."""
        jaro = JaroSimilarity()
        jw_result = self.jw.compute(sample_sequences['pairwise_names'])
        jaro_result = jaro.compute(sample_sequences['pairwise_names'])
        assert np.all(jw_result >= jaro_result - 1e-10)


class TestJaroWinklerValidation:
    """Validation tests for Jaro–Winkler Similarity."""

    def setup_method(self):
        self.jw = JaroWinklerSimilarity()

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            self.jw.compute(123, "abc")
        with pytest.raises(TypeError):
            self.jw.compute("abc", None)

    def test_empty_pairwise_raises(self):
        with pytest.raises(ValueError):
            self.jw.compute([])


class TestJaroWinklerIntegration:
    """Integration tests for Jaro–Winkler Similarity."""

    def test_registry_access(self):
        result = get_distance("jaro_winkler", "MARTHA", "MARHTA")
        assert abs(result - 0.9611111111111111) < 1e-10

    def test_registry_with_kwargs(self):
        result = get_distance("jaro_winkler", "MARTHA", "MARHTA", p=0.0)
        jaro = get_distance("jaro", "MARTHA", "MARHTA")
        assert abs(result - jaro) < 1e-10

    def test_convenience_function(self):
        assert jaro_winkler_similarity("abc", "abc") == 1.0
        assert jaro_winkler_similarity("", "") == 1.0
        assert jaro_winkler_similarity("abc", "xyz") == 0.0

    def test_consistency_with_class(self):
        jw = JaroWinklerSimilarity()
        pairs = [("MARTHA", "MARHTA"), ("DIXON", "DICKSONX")]
        for x, y in pairs:
            assert abs(jaro_winkler_similarity(x, y) - jw.compute(x, y)) < 1e-10

    def test_jw_strictly_greater_than_jaro_with_prefix(self):
        """JW > Jaro when J > 0 and a common prefix exists."""
        x, y = "MARTHA", "MARHTA"  # common prefix "MAR"
        assert jaro_winkler_similarity(x, y) > jaro_similarity(x, y)

class TestStructureMetricsAgainstPublishedValues:
    """Reference figures from the literature, not from this implementation.

    The probe that drove this family found no defects, which is only worth
    something if the numbers are right in the first place. These are the values
    the Jaro and Jaro-Winkler papers give for their own worked examples.
    """

    @pytest.mark.parametrize(
        "x,y,expected",
        [("MARTHA", "MARHTA", 0.944444), ("DWAYNE", "DUANE", 0.822222),
         ("DIXON", "DICKSONX", 0.766667)],
    )
    def test_jaro(self, x, y, expected):
        from distmeasures import get_distance
        assert get_distance("jaro", x, y) == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize(
        "x,y,expected",
        [("MARTHA", "MARHTA", 0.961111), ("DIXON", "DICKSONX", 0.813333)],
    )
    def test_jaro_winkler(self, x, y, expected):
        from distmeasures import get_distance
        assert get_distance("jaro_winkler", x, y) == pytest.approx(expected, abs=1e-6)

    def test_levenshtein_on_the_textbook_pair(self):
        from distmeasures import get_distance
        assert get_distance("edit_distance", "kitten", "sitting") == 3


class TestStructureParametersTakeEffect:
    """Every declared parameter has to change something.

    This package has twice shipped an argument that was accepted and ignored,
    so a parameter that never alters an answer is treated as a defect here
    rather than as a detail.
    """

    def test_asymmetric_edit_costs_make_the_distance_asymmetric(self):
        from distmeasures import get_distance
        forward = get_distance("edit_distance", "abc", "abcde",
                               insert_cost=1.0, delete_cost=5.0)
        backward = get_distance("edit_distance", "abcde", "abc",
                                insert_cost=1.0, delete_cost=5.0)
        assert forward != backward

    def test_a_dear_substitution_is_replaced_by_a_delete_and_an_insert(self):
        from distmeasures import get_distance
        assert get_distance("edit_distance", "abc", "abd", substitute_cost=1.0) == 1.0
        assert get_distance("edit_distance", "abc", "abd", substitute_cost=10.0) == 2.0

    def test_the_gap_penalty_changes_the_alignment(self):
        """Saturating is correct: past a point the alignment stops using gaps."""
        from distmeasures import get_distance
        scores = [get_distance("smith_waterman", "AAAGGGTTT", "AAATTT", gap_penalty=g)
                  for g in (0.0, 0.5, 1.0, 5.0)]
        assert len(set(scores)) > 1, "gap_penalty never altered the score"
        assert scores == sorted(scores, reverse=True), "a dearer gap cannot score higher"

    def test_a_negative_gap_penalty_is_refused(self):
        from distmeasures import get_distance
        with pytest.raises(ValueError, match="gap_penalty must be non-negative"):
            get_distance("smith_waterman", "ACGT", "AGT", gap_penalty=-5.0)

    def test_the_scoring_function_is_used(self):
        from distmeasures import get_distance
        default = get_distance("smith_waterman", "ACGT", "AGT")
        generous = get_distance("smith_waterman", "ACGT", "AGT",
                                scoring_fn=lambda a, b: 5.0)
        assert generous > default

    def test_the_winkler_prefix_weight_is_used(self):
        from distmeasures import get_distance
        plain = get_distance("jaro", "MARTHA", "MARHTA")
        weak = get_distance("jaro_winkler", "MARTHA", "MARHTA", p=0.0)
        strong = get_distance("jaro_winkler", "MARTHA", "MARHTA", p=0.25)
        assert weak == pytest.approx(plain), "p=0 is plain Jaro"
        assert strong > weak


class TestStructurePropertiesHold:
    """Symmetry, identity and bounds, over random pairs rather than examples."""

    SEQUENCE_METRICS = ["damerau_levenshtein", "edit_distance", "jaro",
                        "jaro_winkler", "lcs", "normalized_edit_max",
                        "normalized_edit_sum", "smith_waterman"]
    DISTANCES = {"damerau_levenshtein", "edit_distance", "lcs",
                 "normalized_edit_max", "normalized_edit_sum"}
    BOUNDED = {"jaro", "jaro_winkler", "normalized_edit_max", "normalized_edit_sum"}

    @staticmethod
    def _pairs(n=60):
        rng = np.random.default_rng(4242)
        for _ in range(n):
            yield ("".join(rng.choice(list("abcde"), int(rng.integers(0, 8)))),
                   "".join(rng.choice(list("abcde"), int(rng.integers(0, 8)))))

    @pytest.mark.parametrize("name", SEQUENCE_METRICS)
    def test_symmetric(self, name):
        from distmeasures import get_distance
        for x, y in self._pairs():
            assert get_distance(name, x, y) == pytest.approx(get_distance(name, y, x)), \
                f"{name} disagreed on {x!r} vs {y!r}"

    @pytest.mark.parametrize("name", SEQUENCE_METRICS)
    def test_identity(self, name):
        from distmeasures import get_distance
        for x, _ in self._pairs(20):
            same = get_distance(name, x, x)
            if name in self.DISTANCES:
                assert same == pytest.approx(0.0), f"{name}({x!r}, {x!r}) = {same}"
            elif name in ("jaro", "jaro_winkler") and x:
                assert same == pytest.approx(1.0)

    @pytest.mark.parametrize("name", sorted(BOUNDED))
    def test_bounded(self, name):
        from distmeasures import get_distance
        for x, y in self._pairs():
            assert -1e-12 <= get_distance(name, x, y) <= 1 + 1e-12
