# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Binary distance metrics and similarities."""

from .jaccard import JaccardSimilarity, jaccard_similarity
from .dice import DiceSimilarity, dice_similarity
from .simple_matching import SimpleMatchingSimilarity, simple_matching_similarity
from .russell_rao import RussellRaoSimilarity, russell_rao_similarity
from .yule_q import YuleQSimilarity, yule_q_similarity
from .yule_w import YuleWSimilarity, yule_w_similarity
from .hamann import HamannSimilarity, hamann_similarity
from .ochiai_i import OchiaiISimilarity, ochiai_i_similarity
from .ochiai_ii import OchiaiIISimilarity, ochiai_ii_similarity
from .baroni_urbani_i import BaroniUrbaniISimilarity, baroni_urbani_i_similarity
from .baroni_urbani_ii import BaroniUrbaniIISimilarity, baroni_urbani_ii_similarity
from .sokal_sneath_i import SokalSneathISimilarity, sokal_sneath_i_similarity
from .sokal_sneath_ii import SokalSneathIISimilarity, sokal_sneath_ii_similarity
from .sokal_sneath_iii import SokalSneathIIISimilarity, sokal_sneath_iii_similarity
from .mountford import MountfordSimilarity, mountford_similarity
from .cole import ColeSimilarity, cole_similarity
from .roger_tanimoto import RogerTanimotoSimilarity, roger_tanimoto_similarity
from .goodman_kruskal import GoodmanKruskalSimilarity, goodman_kruskal_similarity
from .hamming import HammingDistance, hamming_distance
__all__ = [
    "JaccardSimilarity", "jaccard_similarity",
    "DiceSimilarity", "dice_similarity",
    "SimpleMatchingSimilarity", "simple_matching_similarity",
    "RussellRaoSimilarity", "russell_rao_similarity",
    "YuleQSimilarity", "yule_q_similarity",
    "YuleWSimilarity", "yule_w_similarity",
    "HamannSimilarity", "hamann_similarity",
    "OchiaiISimilarity", "ochiai_i_similarity",
    "OchiaiIISimilarity", "ochiai_ii_similarity",
    "BaroniUrbaniISimilarity", "baroni_urbani_i_similarity",
    "BaroniUrbaniIISimilarity", "baroni_urbani_ii_similarity",
    "SokalSneathISimilarity", "sokal_sneath_i_similarity",
    "SokalSneathIISimilarity", "sokal_sneath_ii_similarity",
    "SokalSneathIIISimilarity", "sokal_sneath_iii_similarity",
    "MountfordSimilarity", "mountford_similarity",
    "ColeSimilarity", "cole_similarity",
    "RogerTanimotoSimilarity", "roger_tanimoto_similarity",
    "GoodmanKruskalSimilarity", "goodman_kruskal_similarity",
    "HammingDistance", "hamming_distance"
]