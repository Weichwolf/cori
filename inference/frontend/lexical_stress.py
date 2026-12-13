# SPDX-License-Identifier: GPL-3.0-only
"""Use only the primary vowel position from a compiler-side stress dictionary."""

from collections import defaultdict
from functools import lru_cache


@lru_cache(maxsize=2)
def load(path):
    positions = defaultdict(set)
    with path.open() as stream:
        for line in stream:
            fields = line.partition("#")[0].split()
            if len(fields) < 2:
                continue
            word = fields[0].partition("(")[0].lower()
            digits = [p[-1] for p in fields[1:] if p[-1] in "012"]
            if len(digits) > 1:
                index = digits.index("1") if digits.count("1") == 1 else None
                positions[word, len(digits)].add(index)
    return {key:next(iter(values)) for key,values in positions.items()
            if len(values) == 1 and None not in values}
