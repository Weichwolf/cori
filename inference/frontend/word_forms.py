# SPDX-License-Identifier: GPL-3.0-only
"""Derive British inflections from existing entries before guessing sounds."""

import json


def plural(phones):
    final = phones[-1]
    if final in ("s","z","ʃ","ʒ","tʃ","dʒ"):
        return (*phones,"ɪ","z")
    return (*phones,"s" if final in ("p","t","k","f","θ") else "z")


def derive(word,lookup):
    """Use one productive affix only, without recursively guessing stems."""
    if word.endswith("'s") and (stem:=lookup(word[:-2])):
        return plural(stem)
    if len(word)>=5 and word.endswith("s") and not word.endswith(("ss","us","is")):
        if stem:=lookup(word[:-1]):
            return plural(stem)
        if word.endswith(("ches","shes","xes","sses","zes")) and (stem:=lookup(word[:-2])):
            return plural(stem)
        if word.endswith("ies") and (stem:=lookup(word[:-3]+"y")):
            return plural(stem)
    if len(word)>=6 and word.endswith("ily"):
        stem = lookup(word[:-3]+"y")
        if stem and stem[-1] in ("i","iː"):
            return (*stem[:-1],"ɪ","l","i")
    if len(word)>=6 and word.endswith("ly") and (stem:=lookup(word[:-2])):
        return (*stem,"l","i")
    if len(word)>=7 and word.startswith("un") and (stem:=lookup(word[2:])):
        return ("ʌ","n",*stem)
    if len(word)>=8 and word.startswith("dis") and (stem:=lookup(word[3:])):
        return ("d","ɪ","s",*stem)
    return None


class Lexicon(dict):
    """Keep generated pronunciations out of the stable set of known stems."""

    def __init__(self,entries,path):
        super().__init__(entries)
        self.rounded = getattr(entries,"rounded",{}).copy()
        self.reader_ties = getattr(entries, "reader_ties", {}).copy()
        rules = json.loads(path.read_text())
        for word,alias in rules.get("aliases",{}).items():
            if alias not in entries:
                raise ValueError(f"Unknown pronunciation alias {alias}")
            if word not in self and alias in self.rounded:
                self.rounded[word] = self.rounded[alias]
            self.setdefault(word,entries[alias])
        self.stems = frozenset(self) if rules.get("derive") else frozenset()

    def expand(self,words):
        def lookup(word):
            nonlocal stem
            if word in self.stems:
                stem = word
                return self[word]
            return None
        stem = None
        if self.stems:
            for word in words:
                if word not in self and (form:=derive(word,lookup)):
                    self[word] = form
                    if stem in self.rounded:
                        offset = len(form)-len(self[stem]) if word.endswith(stem) else 0
                        self.rounded[word] = tuple(offset+i for i in self.rounded[stem])
