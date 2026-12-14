# SPDX-License-Identifier: GPL-3.0-only
"""Recover the glide in dictionary stops with secondary lip rounding."""

from difflib import SequenceMatcher


class Pronunciations(dict):
    """Keep source phone positions through weighted pronunciation selection."""

    def __init__(self):
        super().__init__()
        self.rounded = {}
        self.reader_ties = {}


def expand(word,phones,lexicon,inventory=None):
    indices = getattr(lexicon,"rounded",{}).get(word)
    if not indices:
        return phones
    canonical = lexicon[word]
    match = SequenceMatcher(None,canonical,phones,autojunk=False)
    # A contextual pronunciation can change the final consonant or vowel.
    positions = {j+k for i,j,count in match.get_matching_blocks()
                 for k in range(count) if i+k in indices}
    if inventory is not None:
        def covered(i):
            if i+1>=len(phones):
                return False
            left,right = phones[i],phones[i+1]
            if right=="ɫ̩":
                if ("ə","l") not in inventory:
                    return False
                right = "ə"
            return ((left,"w",right) in inventory or
                    ((left,"w") in inventory and ("w",right) in inventory))
        positions = {i for i in positions if covered(i)}
    result = []
    for i,p in enumerate(phones):
        if p=="ɫ̩" and i-1 in positions:
            # Realize the syllabic lateral after /w/ as schwa plus /l/.
            result.extend(("ə","l"))
            continue
        result.append(p)
        if i in positions and i+1<len(phones) and phones[i+1]!="w":
            result.append("w")
    return tuple(result)
