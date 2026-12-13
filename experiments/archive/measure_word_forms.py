#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare affix expansion and UK G2P on dictionary entries with known stems."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import tempfile
from random import Random

from inference.frontend.text import phone
from inference.frontend.lexicon import read_lexicon
from experiments.archive.speech import prepare_lexicon
from inference.frontend.word_forms import derive


def measure(path,g2p):
    entries = read_lexicon(path)
    accepted = defaultdict(set)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if fields:
            labels = tuple(phone(token) for token in fields[1:] if not token[0].isdigit())
            accepted[fields[0].lower()].add(labels)
    groups = defaultdict(dict)
    for word in sorted(accepted):
        if not word.replace("'","").isalpha() or not word.isascii():
            continue
        def lookup(stem):
            return entries.get(stem) if stem!=word else None
        if form:=derive(word,lookup):
            suffix = next((part for part in ("'s","s","ily","ly") if word.endswith(part)),None)
            groups[suffix or word[:2]][word] = tuple(form)
    rng = Random(351)
    for label,group in sorted(groups.items()):
        if len(group)>50:
            groups[label] = dict(rng.sample(list(group.items()),50))
    words = sorted(w for group in groups.values() for w in group)
    with tempfile.TemporaryDirectory() as tmp:
        dictionary = Path(tmp)/"empty.dict"
        dictionary.touch()
        predicted = prepare_lexicon(" ".join(words),dictionary,g2p)
    for label,group in sorted(groups.items()):
        print(label,len(group),sum(predicted[w] in accepted[w] for w in group),
              sum(p in accepted[w] for w,p in group.items()))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dictionary",type=Path)
    cli.add_argument("--g2p",default="english_uk_mfa")
    args = cli.parse_args()
    measure(args.dictionary,args.g2p)
