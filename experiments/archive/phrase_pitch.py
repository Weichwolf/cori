#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit and predict word F0 from a single text clause and its punctuation."""

import argparse
from bisect import bisect_left
from collections import Counter
from difflib import SequenceMatcher
from functools import partial
from itertools import chain
import json
from multiprocessing import Pool
from pathlib import Path

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, phone
from inference.frontend.lexicon import phrase_parts

CENTER_HZ = 214
MIN_OBSERVATIONS = 36
MAX_FEATURES = 3000
RESIDUAL_LIMIT_CENTS = 140


def examples(text,links=(),trailing=(),previous_mark="."):
    parts = phrase_parts(text,links,trailing)
    for index, part in enumerate(parts):
        words = WORD.findall(part)
        count = len(words)
        following = parts[index+1].strip() if index+1 < len(parts) else "."
        before = parts[index-1].strip() if index else previous_mark
        for i, word in enumerate(words):
            previous = words[i-1] if i else before
            after = words[i+1] if i+1 < count else following
            remaining = count-i-1
            slot = min(7, int(8*(i+.5)/count))
            yield word, (
                "bias", f"p{slot}", f"left{min(5,i)}", f"right{min(5,remaining)}",
                f"length{min(count,15)}", f"len{min(len(word),10)}", "word"+word,
                "prev"+previous, "next"+after, f"end{following}{min(4,remaining)}",
                f"start{before}{min(3,i)}", f"pos{slot//2}{word}", f"l{min(i,2)}{word}",
                f"r{min(remaining,2)}{word}", f"span{min(4,count//3)}{slot}",
                f"tail{min(remaining,2)}{min(8,len(word))}",
            )


def predict(text, model, previous_mark="."):
    for word, features in examples(text,model.get("linked_commas",()),
                                   model.get("trailing_commas",()),previous_mark):
        cents = sum(model.get(feature, 0) for feature in features)
        yield word, CENTER_HZ * 2**(cents/1200)


def observations(clips, corpus):
    import numpy as np
    from experiments.archive.build_bank import level_and_pitch
    from training.corpus.alignment_io import load_pcm, read_tier

    result = []
    cache = {}
    for clip in clips:
        signal = load_pcm(corpus/"decoded", clip["track"], cache)
        grid = corpus/"textgrids"/(clip["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        centres = [(a+b)/2 for a,b,label in read_tier(grid,"phones")
                   if b-a >= .03 and (p := phone(label)) and p[0] in VOWELS]
        targets = list(examples(clip["text"]))
        matches = SequenceMatcher(None, [w for _,_,w in words],
                                  [w for w,_ in targets], autojunk=False)
        for i,j,size in matches.get_matching_blocks():
            for offset in range(size):
                start, stop, _ = words[i+offset]
                vowels = centres[bisect_left(centres,start):bisect_left(centres,stop)]
                hz = [level_and_pitch(signal, round((clip["offset_seconds"]+t)*RATE))[1]
                      for t in vowels]
                valid = [value for value in hz if 125 < value < 335]
                if valid:
                    cents = 1200*np.log2(np.median(valid)/CENTER_HZ)
                    result.append((targets[j+offset][1], cents))
    return result


def fit(rows, max_features=MAX_FEATURES):
    import numpy as np
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import lsqr

    counts = Counter(feature for features,_ in rows for feature in features)
    vocab = {feature:i for i,(feature,n) in enumerate(counts.most_common(max_features))
             if n >= MIN_OBSERVATIONS}
    if not vocab:
        raise ValueError("Insufficient voiced words to fit phrase pitch")
    labels = [[vocab[f] for f in features if f in vocab] for features,_ in rows]
    indices = np.cumsum([0]+list(map(len,labels)))
    matrix = csr_matrix((np.ones(indices[-1]), list(chain.from_iterable(labels)), indices),
                        shape=(len(rows),len(vocab)))
    target = np.array([cents for _,cents in rows])
    weights = np.ones(len(rows))
    # Iteratively downweight extreme readings and pitch detection errors.
    for _ in range(3):
        beta = lsqr(diags(weights)@matrix, target*weights, damp=5, iter_lim=150)[0]
        residual = abs(matrix@beta-target)
        weights = np.sqrt(1/np.maximum(1,residual/RESIDUAL_LIMIT_CENTS))
    return {name:round(float(beta[i]),1) for name,i in vocab.items()}


def fit_register(books, reference, residual_features=0):
    """Align training registers in cents, then fit an optional target-book residual."""
    from statistics import median

    if reference not in books or not books[reference]:
        raise ValueError("Expected voiced training data for the reference book")
    centres = {book:median(cents for _,cents in rows) for book,rows in books.items() if rows}
    aligned = [(features,cents-centres[book]+centres[reference])
               for book,rows in books.items() for features,cents in rows]
    shared = fit(aligned)
    if not residual_features:
        return shared
    residuals = [(features,cents-sum(shared.get(f,0.) for f in features))
                 for features,cents in books[reference]]
    correction = fit(residuals,residual_features)
    return {k:round(v+correction.get(k,0.),1) for k,v in shared.items()}


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reference-book",type=int,
                        help="Match the median training register of this track group (track // 100)")
    parser.add_argument("--residual-features",type=int,default=0)
    args = parser.parse_args()
    if args.jobs < 1 or args.residual_features < 0 or (args.residual_features and args.reference_book is None):
        parser.error("Use positive job counts and request residuals only with a reference book")
    clips = json.loads((args.corpus/"clips.json").read_bytes())
    reserved = {6,13,22,103,109,203,218,305,337}
    if any(c["role"] != "inventory" or c["track"] in reserved for c in clips):
        parser.error("Expected an inventory-only four-book corpus without reserved chapters")
    books = {}
    groups = sorted({clip["track"]//100 for clip in clips}) if args.reference_book is not None else [None]
    with Pool(args.jobs) as pool:
        for group in groups:
            selected = [c for c in clips if group is None or c["track"]//100 == group]
            batches = pool.map(partial(observations, corpus=args.corpus),
                               np.array_split(selected, 3*args.jobs))
            books[group] = list(chain.from_iterable(batches))
    model = (fit(books[None]) if args.reference_book is None else
             fit_register(books,args.reference_book,args.residual_features))
    args.output.write_text(json.dumps(model, separators=(",",":")))
    print(f"Trained {len(model)} features on {sum(map(len,books.values()))} voiced words")


if __name__ == "__main__":
    main()
