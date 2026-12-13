# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the text measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "levenshtein_similarity": dict(
        kind='similarity',
        range=(0.0, 1.0),
        symmetric=True,
        metric=False,
        input='strings',
        identity=1.0,
        conversion='1-s',
        reference='Levenshtein (1966)',
        function='levenshtein_similarity',
        notes='1 - lev(x, y) / max(|x|, |y|), as rapidfuzz Levenshtein.normalized_similarity; '
              '1 minus normalized_edit_max. Not the InDel "ratio" of rapidfuzz.fuzz.',
    ),
    "ngram_jaccard": dict(
        kind='similarity',
        range=(0.0, 1.0),
        symmetric=True,
        metric=False,
        input='strings',
        identity=1.0,
        conversion='1-s',
        reference='Ukkonen (1992)',
        function='ngram_jaccard_similarity',
        notes='Jaccard similarity of the sets of n-grams (n=2 by default); '
              'its conversion 1 - s is a metric on the sets.',
    ),
    "ngram_cosine": dict(
        kind='similarity',
        range=(0.0, 1.0),
        symmetric=True,
        metric=False,
        input='strings',
        identity=1.0,
        conversion='1-s',
        reference='Ukkonen (1992)',
        function='ngram_cosine_similarity',
        notes='Cosine of the n-gram count vectors (n=2 by default).',
    ),
    "string_hamming": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=True,
        input='strings',
        identity=0.0,
        reference='Hamming (1950)',
        function='string_hamming_distance',
        notes='The number of differing positions between items of the same length '
              '(the proportion with normalize=True); undefined for different lengths.',
    ),
    "monge_elkan": dict(
        kind='similarity',
        range=(0.0, 1.0),
        symmetric=False,
        metric=False,
        input='strings',
        identity=1.0,
        conversion='1-s',
        reference='Monge and Elkan (1996)',
        function='monge_elkan_similarity',
        notes='Each token of x scored by its best match in y under an inner similarity '
              '(Jaro-Winkler by default), averaged. Not symmetric.',
    ),
}
