#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict duration adjustments from clause position, words and pronunciation."""

from collections import Counter
import math

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS


def features(words, i, phones, mark):
    left = words[i-1] if i else "^"
    right = words[i+1] if i+1<len(words) else mark
    remaining = len(words)-1-i
    last = min(remaining,2)
    n = min(8,len(phones))
    syllables = min(4,sum(p[0] in VOWELS for p in phones))
    word = words[i]
    return ("bias", f"n{n}",f"v{syllables}",f"l{min(i,3)}",f"r{min(remaining,4)}",
            f"count{min(len(words),16)}",f"end{last}{mark}",f"tail{last}{n}",
            f"head{min(2,i)}{n}",f"size{min(len(words),5)}{n}",f"w{word}",
            f"prev{left}",f"next{right}",f"final{last}{word}",f"pair{word}_{right}",
            f"first{phones[0]}",f"last{phones[-1]}",f"stop{last}{phones[-1]}",
            f"shape{n}{syllables}",f"length{min(len(word),10)}")


def timing_features(words, i, phones, mark, durations):
    """Condition the residual on the duration already assigned by the lexicon."""
    terms = features(words,i,phones,mark)
    remaining = min(2,len(words)-1-i)
    span = sum(durations)*1000/RATE
    pace = min(16,round(span/len(phones)/10))
    size = min(8,len(phones))
    length = min(25,round(span/30))
    vowels = [p for p in phones if p[0] in VOWELS]
    nucleus = vowels[-1] if vowels else "-"
    return (*terms,f"b{length}",f"p{pace}",f"q{remaining}_{pace}",f"z{size}_{length}",
            f"a{remaining}_{nucleus}",f"u{nucleus}",f"e{remaining}_{length}",
            f"j{remaining}_{min(3,len(vowels))}_{size}",f"g{size}_{pace}")


def adjust(model, words, i, phones, mark, durations):
    terms = (timing_features(words,i,phones,mark,durations) if model.get("timing_v2")
             else features(words,i,phones,mark))
    score = sum(model.get(f,0) for f in terms)
    scale = math.exp(max(-.5,min(.62,score/1000)))
    return [max(1,round(value*scale)) for value in durations]


def fit(examples):
    import numpy as np
    from scipy.sparse import csr_matrix,diags
    from scipy.sparse.linalg import spsolve

    counts = Counter(f for terms,_ in examples for f in terms)
    vocab = {term:i for i,(term,count) in enumerate(counts.most_common(1250)) if count>=36}
    columns,offsets = [],[0]
    for terms,_ in examples:
        columns.extend(vocab[f] for f in terms if f in vocab)
        offsets.append(len(columns))
    x = csr_matrix((np.ones(len(columns)),columns,offsets),shape=(len(examples),len(vocab)))
    y = np.array([value for _,value in examples])
    residual = y
    for _ in range(5):
        w = 1/np.maximum(1,abs(residual)/.16)
        beta = spsolve(x.T@diags(w)@x+diags(np.full(len(vocab),12.)),x.T@(w*y))
        residual = y-x@beta
    return {key:round(float(beta[i])*1000) for key,i in vocab.items() if abs(beta[i])>.002}


def train(corpus, bank, jobs, *, condition_on_duration=False):
    from concurrent.futures import ProcessPoolExecutor
    import json
    from experiments.archive.phone_envelope import RESERVED

    rows = json.loads((corpus/"clips.json").read_bytes())
    tracks = sorted({r["track"] for r in rows})
    if not tracks or set(tracks)&RESERVED or any(r["role"]!="inventory" for r in rows):
        raise ValueError("Expected inventory chapters only")
    width = math.ceil(len(rows)/jobs)
    batches = [(corpus,bank,rows[i:i+width],condition_on_duration) for i in range(0,len(rows),width)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        examples = [row for group in pool.map(observations,batches) for row in group]
    if not examples:
        raise ValueError("No words matched the training text")
    print(len(examples),"matched training words")
    model = fit(examples)
    if condition_on_duration:
        model["timing_v2"] = 1
    return {"word_rhythm":model,"rhythm_tracks":tracks}


def observations(batch):
    from difflib import SequenceMatcher
    from experiments.archive.bank import RATE
    from inference.frontend.text import WORD, chunks
    from training.corpus.alignment_io import read_tier
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon

    corpus,bank,rows,condition_on_duration = batch
    data = read_voice(bank)
    if condition_on_duration:
        data["phrase_model"].pop("word_rhythm",None)
    elif "word_rhythm" in data["phrase_model"]:
        raise ValueError("Use the original bank before rhythm adjustment")
    voice = Voice(data,read_lexicon(bank/"pronunciation.dict"))
    result = []

    def record(words, i, phones, mark, durations):
        terms = (timing_features(words,i,phones,mark,durations) if condition_on_duration
                 else features(words,i,phones,mark))
        planned.append((words[i],sum(durations)/RATE,terms))

    for row in rows:
        if any(w not in voice.lexicon and w not in data["observed_pronunciations"]
               for w in WORD.findall(chunks(row["text"]))):
            continue
        planned = []
        voice.plan(row["text"],observe_word=record)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        actual = [(word,b-a) for a,b,word in read_tier(grid,"words") if WORD.fullmatch(word)]
        match = SequenceMatcher(None,[p[0] for p in planned],[v[0] for v in actual],autojunk=False)
        for a,b,length in match.get_matching_blocks():
            for k in range(length):
                _,duration,terms = planned[a+k]
                ratio = actual[b+k][1]/duration
                if .36 < ratio < 2.9:
                    result.append((terms,math.log(ratio)))
    return result


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--condition-on-duration",action="store_true",
                        help="Fit a fresh residual using the initial pronunciation timing")
    args = parser.parse_args()
    if args.jobs < 1 or args.output.exists():
        parser.error("Use a positive job count and a new output path")
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    model.update(train(args.corpus,args.bank,args.jobs,condition_on_duration=args.condition_on_duration))
    args.output.write_text(json.dumps(model,ensure_ascii=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
