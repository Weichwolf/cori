# SPDX-License-Identifier: GPL-3.0-only
"""Measure dependency structure around a candidate spoken phrase boundary."""

from functools import lru_cache


def parser(path):
    from ufal.udpipe import Model,Sentence

    model = Model.load(str(path))
    if model is None:
        raise ValueError("Cannot load dependency model")

    @lru_cache(maxsize=128)
    def parse(words):
        sentence = Sentence()
        for word in words:
            sentence.addWord(word)
        if not model.tag(sentence,"") or not model.parse(sentence,""):
            raise ValueError("Cannot parse clause")
        return tuple((w.upostag,w.head-1,w.deprel) for w in sentence.words[1:])

    return parse


@lru_cache(maxsize=128)
def spans(tree):
    """Find the first and last token of each dependency subtree."""
    size = len(tree)
    edges = [[i,i] for i in range(size)]
    for i,(_,head,_) in enumerate(tree):
        for _ in range(size):
            if head==-1:
                break
            if not 0<=head<size:
                raise ValueError("Invalid dependency head")
            edges[head][0] = min(edges[head][0],i)
            edges[head][1] = max(edges[head][1],i)
            head = tree[head][1]
        else:
            raise ValueError("Cycle in dependency tree")
    return edges


def features(tree,i):
    edges = spans(tree)
    crossing = [(j,h) for j,(_,h,_) in enumerate(tree) if h>=0 and (j<i)!=(h<i)]
    values = [min(4,len(crossing)),int(len(crossing)==1),
              int(any(abs(j-h)==1 for j,h in crossing)),
              int(any(h<0 for _,h,_ in tree[:i]))]
    for pos in (i-1,i):
        tag,head,_ = tree[pos]
        values.extend(int(tag==t) for t in ("NOUN","VERB","ADJ","ADV","AUX","ADP","PRON"))
        values.extend((int(head==-1),int(head>=i),min(abs(pos-head),8)/4))
    for side in (0,1):
        # Subtrees ending immediately before or starting immediately after the cut.
        boundary = i-1 if side else i
        groups = [(b-a+1,tree[j][2].split(":")[0]) for j,(a,b) in enumerate(edges)
                  if (a,b)[side]==boundary and a<b]
        size = max((n for n,_ in groups),default=0)
        values.extend((min(size,10)/5,len(groups),int(size>=4)))
        for relation in ("nsubj","obj","conj","advcl","acl","obl","nmod","ccomp","xcomp"):
            values.append(int(any(rel==relation for _,rel in groups)))
    return values


def matrix(words,parse):
    import numpy as np
    from inference.frontend.lexical_features import features as lexical

    tree = parse(tuple(words))
    return np.array([lexical(words,i)+features(tree,i) for i in range(2,len(words)-1)])


def decision(x,weights,rank):
    import numpy as np
    from scipy.special import expit

    probabilities = expit(x@np.asarray(weights)/20)
    risk = 1-np.prod(1-probabilities)
    return float(risk),2+int(np.argmax(x@rank))


def punctuate(text,parse,model,threshold=.6):
    """Insert at most one comma per original clause, preserving the word sequence."""
    from inference.frontend.lexicon import phrase_parts
    from experiments.archive.speech import WORD

    parts = phrase_parts(text)
    for index,part in enumerate(parts):
        tokens = list(WORD.finditer(part))
        if len(tokens)<4:
            continue
        words = [m.group() for m in tokens]
        risk,cut = decision(matrix(words,parse),model["weights"],model["rank"])
        if risk>=threshold:
            end = tokens[cut-1].end()
            parts[index] = part[:end]+","+part[end:]
    return "".join(parts)


def fit_locations(groups,penalty=.5):
    """Conditional logit over positions, with equal total weight per paused clause."""
    import numpy as np
    from scipy.optimize import minimize

    if not groups:
        raise ValueError("Expected at least one clause with a long internal pause")
    x = np.vstack([values for values,_ in groups])
    y = np.concatenate([target/target.sum() for _,target in groups])
    offsets = np.cumsum([0]+[len(values) for values,_ in groups])
    ids = np.repeat(np.arange(len(groups)),np.diff(offsets))

    def objective(weights):
        scores = x@weights
        centered = scores-np.maximum.reduceat(scores,offsets[:-1])[ids]
        values = np.exp(centered)
        totals = np.add.reduceat(values,offsets[:-1])
        error = np.log(totals).sum()-y@centered
        gradient = x.T@(values/totals[ids]-y)
        return error+penalty*(weights@weights)/2,gradient+penalty*weights

    fit = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return np.rint(fit.x*20).astype(int)


def train(corpus,parse):
    import numpy as np
    from experiments.archive.phrase_break import fit, observations

    @lru_cache(maxsize=None)
    def cached(words):
        return matrix(words,parse)

    def extract(words,index):
        return cached(tuple(words))[index-2]

    clauses = []
    rows = list(observations(corpus,clauses=clauses,extract=extract))
    if not rows:
        raise ValueError("No aligned syntax examples")
    tracks,x,gaps = map(np.asarray,zip(*rows))
    groups = [(track,cached(tuple(words)),np.asarray(times)>=120) for track,words,times in clauses]

    def estimate(exclude):
        keep = tracks%5!=exclude if exclude is not None else np.ones(len(x),bool)
        weights = fit(x[keep],gaps[keep])
        rank = fit_locations([(values,mask[1:-1]) for track,values,mask in groups
                              if track%5!=exclude and mask[1:-1].any()])
        return weights,rank

    selected = paused = direct = ranked = 0
    for fold in range(5):
        weights,rank = estimate(fold)
        for track,values,mask in groups:
            if track%5!=fold:
                continue
            risk,cut = decision(values,weights,rank)
            if risk>=.6:
                selected += 1
                paused += int(mask.any())
                direct += int(mask[np.argmax(values@weights)+1])
                ranked += int(mask[cut-1])
    print(dict(clauses=len(groups),selected=selected,paused=paused,direct=direct,ranked=ranked))
    weights,rank = estimate(None)
    return dict(tracks=sorted(set(tracks.tolist())),weights=weights.tolist(),rank=rank.tolist())


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    import sys

    parser_args = argparse.ArgumentParser(description=__doc__)
    parser_args.add_argument("grammar",type=Path)
    parser_args.add_argument("model",type=Path)
    parser_args.add_argument("--train",type=Path,metavar="INVENTORY")
    args = parser_args.parse_args()
    parse = parser(args.grammar)
    if args.train:
        if args.model.exists():
            parser_args.error("Use a fresh model path")
        result = train(args.train,parse)
        with args.model.open("x") as stream:
            json.dump(result,stream,separators=(",",":"))
    else:
        model = json.loads(args.model.read_bytes())
        for line in sys.stdin:
            print(punctuate(line.rstrip("\n"),parse,model),flush=True)
