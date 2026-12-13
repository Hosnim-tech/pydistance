# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Demonstration of Edit Distance (Levenshtein) metrics for sequence comparison.

This demo shows various applications of edit distance:
1. Basic string comparison
2. Spell checking / fuzzy matching
3. DNA sequence comparison
4. Pairwise similarity matrices
5. Custom costs for domain-specific applications

Edit distance measures the minimum number of single-element edits
(insertions, deletions, substitutions) needed to transform one
sequence into another.
"""

from distmeasures import get_distance
from distmeasures.structure import (
    edit_distance,
    normalized_edit_distance_sum,
    normalized_edit_distance_max,
    EditDistance,
    NormalizedEditDistanceMax,
)


def example_basic_usage():
    """Basic examples of edit distance computation."""
    print("=" * 60)
    print("BASIC EDIT DISTANCE USAGE")
    print("=" * 60)
    
    # Classic example: "kitten" -> "sitting"
    dist = edit_distance("kitten", "sitting")
    print(f"\n'kitten' -> 'sitting': {dist:.0f} edits")
    print("  Step 1: kitten -> sitten (substitute k with s)")
    print("  Step 2: sitten -> sittin (substitute e with i)")
    print("  Step 3: sittin -> sitting (insert g)")
    
    # Identical strings
    print(f"\n'hello' -> 'hello': {edit_distance('hello', 'hello'):.0f} edits (identical)")
    
    # Empty strings
    print(f"\n'' -> 'abc': {edit_distance('', 'abc'):.0f} edits (insert all)")
    print(f"'abc' -> '': {edit_distance('abc', ''):.0f} edits (delete all)")
    
    # Using registry
    registry_dist = get_distance("edit_distance", "algorithm", "altruistic")
    print(f"\n'algorithm' -> 'altruistic' (via registry): {registry_dist:.0f} edits")


def example_spell_checking():
    """Spell checking / fuzzy matching application."""
    print("\n" + "=" * 60)
    print("SPELL CHECKING / FUZZY MATCHING")
    print("=" * 60)
    
    # Dictionary of correct words
    dictionary = [
        "algorithm", "analysis", "computer", "database", "function",
        "interface", "library", "network", "object", "program",
        "recursion", "software", "variable", "internet", "programming"
    ]
    
    # Misspelled words to correct
    misspellings = ["algoritm", "analisys", "progarm", "datbase", "funtion"]
    
    print("\nFinding best matches for misspelled words:")
    print("-" * 45)
    
    ed = EditDistance()
    
    for misspelled in misspellings:
        # Compute distance to all dictionary words
        distances = []
        for word in dictionary:
            d = ed.compute(misspelled, word)
            distances.append((word, d))
        
        # Sort by distance
        distances.sort(key=lambda x: x[1])
        
        # Get top suggestions
        print(f"\n'{misspelled}':")
        for word, dist in distances[:3]:
            print(f"  -> '{word}' (edit distance: {dist:.0f})")


def example_normalized_distances():
    """Demonstrate normalized edit distance variants."""
    print("\n" + "=" * 60)
    print("NORMALIZED EDIT DISTANCES")
    print("=" * 60)
    
    # Compare different normalizations
    pairs = [
        ("cat", "bat"),        # 1 edit, same length
        ("cat", "cart"),       # 1 edit, different length
        ("short", "shortest"), # 2 edits, different length
        ("abc", "xyz"),        # 3 edits, same length (all different)
    ]
    
    print("\nComparison of normalization methods:")
    print("-" * 70)
    print(f"{'Pair':<25} {'Raw':<8} {'Sum Norm':<12} {'Max Norm':<12}")
    print("-" * 70)
    
    for x, y in pairs:
        raw = edit_distance(x, y)
        sum_norm = normalized_edit_distance_sum(x, y)
        max_norm = normalized_edit_distance_max(x, y)
        
        pair_str = f"'{x}' -> '{y}'"
        print(f"{pair_str:<25} {raw:<8.1f} {sum_norm:<12.4f} {max_norm:<12.4f}")
    
    print("\nNote:")
    print("  - Sum normalized: d(x,y) / (len(x) + len(y))")
    print("  - Max normalized: d(x,y) / max(len(x), len(y))")
    print("  - Max normalization >= Sum normalization (always)")


def example_dna_sequences():
    """DNA sequence comparison application."""
    print("\n" + "=" * 60)
    print("DNA SEQUENCE COMPARISON")
    print("=" * 60)
    
    # DNA sequences (lists of nucleotides)
    sequences = {
        "Reference": ["A", "T", "G", "C", "G", "A", "T", "C"],
        "Mutation1": ["A", "T", "G", "T", "G", "A", "T", "C"],  # 1 mutation: C->T
        "Mutation2": ["A", "T", "G", "C", "G", "A"],            # Deletion: 2 bases removed
        "Insertion": ["A", "T", "G", "A", "C", "G", "A", "T", "C"],  # 1 insertion
    }
    
    print("\nDNA Sequences:")
    for name, seq in sequences.items():
        print(f"  {name:>10}: {''.join(seq)}")
    
    print("\nEdit distances from Reference:")
    print("-" * 45)
    
    ref = sequences["Reference"]
    for name, seq in sequences.items():
        if name != "Reference":
            dist = edit_distance(ref, seq)
            norm_dist = normalized_edit_distance_max(ref, seq)
            print(f"  {name:>10}: {dist:.0f} edits ({norm_dist:.1%} difference)")
    
    # Pairwise comparison
    print("\nPairwise DNA similarity matrix (normalized, max):")
    seq_list = list(sequences.values())
    seq_names = list(sequences.keys())
    
    ned = NormalizedEditDistanceMax()
    pairwise = ned.compute(seq_list)
    
    # Pretty print matrix
    print(f"{'':>12}", end="")
    for name in seq_names:
        print(f" {name[:8]:>10}", end="")
    print()
    
    for i, name in enumerate(seq_names):
        print(f"{name:>12}", end="")
        for j in range(len(seq_names)):
            print(f" {pairwise[i, j]:>10.3f}", end="")
        print()


def example_custom_costs():
    """Demonstrate custom operation costs for domain-specific applications."""
    print("\n" + "=" * 60)
    print("CUSTOM OPERATION COSTS")
    print("=" * 60)
    
    ed = EditDistance()
    
    # Example: Keyboard typos (adjacent keys are more likely)
    # Make substitution cheap, deletion expensive
    print("\nScenario 1: Keyboard Typo Model")
    print("  Substitution is cheap (0.5), deletion is expensive (2.0)")
    
    examples = [
        ("hello", "hallo"),  # a and e are close on keyboard
        ("hello", "helo"),   # missing a letter (harder typo)
    ]
    
    for x, y in examples:
        default_cost = ed.compute(x, y)
        typo_cost = ed.compute(x, y, substitute_cost=0.5, delete_cost=2.0)
        print(f"\n  '{x}' -> '{y}':")
        print(f"    Default cost: {default_cost:.1f}")
        print(f"    Typo model:   {typo_cost:.1f}")
    
    # Example: OCR correction (some characters look similar)
    print("\n\nScenario 2: OCR Correction Model")
    print("  Substitution is more expensive than insertion (common OCR errors)")
    
    ocr_examples = [
        ("rn", "m"),      # 'rn' often misread as 'm'
        ("l1", "li"),     # '1' and 'i' confusion
    ]
    
    for x, y in ocr_examples:
        standard = ed.compute(x, y)
        ocr_model = ed.compute(x, y, substitute_cost=0.3, insert_cost=1.0, delete_cost=1.0)
        print(f"\n  '{x}' -> '{y}':")
        print(f"    Standard:  {standard:.1f}")
        print(f"    OCR model: {ocr_model:.1f}")


def example_pairwise_matrix():
    """Compute and visualize a pairwise distance matrix."""
    print("\n" + "=" * 60)
    print("PAIRWISE DISTANCE MATRIX")
    print("=" * 60)
    
    # Words to compare
    words = ["cat", "bat", "car", "card", "cart", "chart"]
    
    print(f"\nComparing {len(words)} words: {words}")
    
    # Compute pairwise edit distances
    ed = EditDistance()
    distances = ed.compute(words)
    
    # Print matrix
    print("\nEdit Distance Matrix:")
    print("-" * (12 + len(words) * 7))
    
    print(f"{'':>12}", end="")
    for word in words:
        print(f" {word:>6}", end="")
    print()
    
    for i, word in enumerate(words):
        print(f"{word:>12}", end="")
        for j in range(len(words)):
            print(f" {distances[i, j]:>6.0f}", end="")
        print()
    
    # Find most similar pairs
    print("\nMost similar pairs (lowest edit distance):")
    pairs = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            pairs.append((words[i], words[j], distances[i, j]))
    
    pairs.sort(key=lambda x: x[2])
    for w1, w2, d in pairs[:5]:
        print(f"  '{w1}' <-> '{w2}': {d:.0f} edits")
    
    # Compute normalized version
    print("\nNormalized Distance Matrix (max):")
    ned = NormalizedEditDistanceMax()
    norm_distances = ned.compute(words)
    
    print(f"{'':>12}", end="")
    for word in words:
        print(f" {word:>6}", end="")
    print()
    
    for i, word in enumerate(words):
        print(f"{word:>12}", end="")
        for j in range(len(words)):
            print(f" {norm_distances[i, j]:>6.2f}", end="")
        print()


def example_fuzzy_search():
    """Implement a simple fuzzy search using edit distance."""
    print("\n" + "=" * 60)
    print("FUZZY SEARCH APPLICATION")
    print("=" * 60)
    
    # Database of items
    items = [
        "python programming",
        "java development",
        "machine learning",
        "deep learning",
        "data science",
        "artificial intelligence",
        "neural networks",
        "computer vision",
        "natural language processing",
        "web development",
    ]
    
    # Search queries (potentially with typos)
    queries = ["machin lerning", "deap larning", "python"]
    
    print("\nFuzzy searching in a database of topics:")
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        print("-" * 40)
        
        # Score each item
        scores = []
        for item in items:
            # Use normalized distance for fair comparison across lengths
            dist = normalized_edit_distance_sum(query, item)
            similarity = 1 - dist  # Convert to similarity
            scores.append((item, similarity, dist))
        
        # Sort by similarity (descending)
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Show top results
        print("Top matches:")
        for item, sim, _dist in scores[:3]:
            print(f"  [{sim:.1%}] {item}")


def example_metric_properties():
    """Verify that edit distance satisfies metric properties."""
    print("\n" + "=" * 60)
    print("METRIC PROPERTIES VERIFICATION")
    print("=" * 60)
    
    ed = EditDistance()
    
    # Test sequences
    a, b, c = "hello", "hallo", "world"
    
    # 1. Non-negativity: d(x, y) >= 0
    d_ab = ed.compute(a, b)
    print(f"\n1. Non-negativity: d('{a}', '{b}') = {d_ab:.0f} >= 0 OK")
    
    # 2. Identity: d(x, x) = 0
    d_aa = ed.compute(a, a)
    print(f"2. Identity: d('{a}', '{a}') = {d_aa:.0f} = 0 OK")
    
    # 3. Symmetry: d(x, y) = d(y, x)
    d_ab = ed.compute(a, b)
    d_ba = ed.compute(b, a)
    print(f"3. Symmetry: d('{a}', '{b}') = {d_ab:.0f}, d('{b}', '{a}') = {d_ba:.0f}")
    print(f"   Equal: {d_ab == d_ba} OK")
    
    # 4. Triangle inequality: d(x, z) <= d(x, y) + d(y, z)
    d_ab = ed.compute(a, b)
    d_bc = ed.compute(b, c)
    d_ac = ed.compute(a, c)
    
    print("4. Triangle inequality:")
    print(f"   d('{a}', '{b}') = {d_ab:.0f}")
    print(f"   d('{b}', '{c}') = {d_bc:.0f}")
    print(f"   d('{a}', '{c}') = {d_ac:.0f}")
    print(f"   {d_ac:.0f} <= {d_ab:.0f} + {d_bc:.0f} = {d_ab + d_bc:.0f}")
    print(f"   Holds: {d_ac <= d_ab + d_bc} OK")


def example_list_input():
    """Demonstrate edit distance on lists of arbitrary elements."""
    print("\n" + "=" * 60)
    print("EDIT DISTANCE ON LISTS")
    print("=" * 60)
    
    # Unlike strings, lists can contain any comparable elements
    
    # Numeric lists
    print("\n1. Numeric lists:")
    list1 = [1, 2, 3, 4, 5]
    list2 = [1, 2, 4, 5]  # Missing 3
    dist = edit_distance(list1, list2)
    print(f"   {list1} -> {list2}")
    print(f"   Edit distance: {dist:.0f} (1 deletion)")
    
    # Word lists (e.g., sentence comparison)
    print("\n2. Word lists (sentence comparison):")
    sentence1 = ["the", "quick", "brown", "fox"]
    sentence2 = ["the", "slow", "brown", "dog"]
    dist = edit_distance(sentence1, sentence2)
    print(f"   {sentence1}")
    print(f"   {sentence2}")
    print(f"   Edit distance: {dist:.0f} (2 word substitutions)")
    
    # Tuple/object lists
    print("\n3. Tuple lists (coordinate paths):")
    path1 = [(0, 0), (1, 0), (1, 1), (2, 1)]
    path2 = [(0, 0), (1, 1), (2, 1)]  # Different route
    dist = edit_distance(path1, path2)
    print(f"   {path1}")
    print(f"   {path2}")
    print(f"   Edit distance: {dist:.0f}")


if __name__ == "__main__":
    example_basic_usage()
    example_spell_checking()
    example_normalized_distances()
    example_dna_sequences()
    example_custom_costs()
    example_pairwise_matrix()
    example_fuzzy_search()
    example_metric_properties()
    example_list_input()
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
