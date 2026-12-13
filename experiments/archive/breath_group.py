#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate likely breathing points from text rhythm and competing syntactic breaks."""

import json
import numpy as np
from scipy.special import expit,softmax

from experiments.archive.clause_syntax import matrix, spans, fit_locations
from experiments.archive.phrase_break import observations, fit
from inference.frontend.lexical_features import GROUPS, SYLLABLE, features as lexical_features

CLAUSE_THRESHOLD = .7
LOCATION_THRESHOLD = .4
PAUSE_MS = 290
POSITION_FEATURES = 10


def seconds(word):
    """Approximate speaking time using only spelling and function word classes."""
    if any(word in group for group in GROUPS):
        return .07+.03*len(word)
    return .11+.03*len(word)+.055*max(1,len(SYLLABLE.findall(word)))


def design(words,parse):
    tree = parse(tuple(words))
    edges = spans(tree)
    elapsed = np.cumsum([0]+[seconds(w) for w in words])
    base = matrix(words,parse)
    extras = []
    for i in range(2,len(words)-1):
        left,right = elapsed[i],elapsed[-1]-elapsed[i]
        # Time back to the nearest governor outside the proposed phrase.
        crossing = [(min(k,h),max(k,h)) for k,(_,h,_) in enumerate(tree)
                    if h>=0 and (h<i)!=(k<i)]
        before = min((left-elapsed[k+1] for k,h in crossing),default=0)
        after = min((elapsed[h]-left for k,h in crossing),default=0)
        sub = [elapsed[b+1]-elapsed[a] for a,b in edges if a==i]
        prior = [elapsed[b+1]-elapsed[a] for a,b in edges if b==i-1]
        extras.append([left,right,min(left,right),min(left,3),min(right,3),
                       min(left,2),min(right,2),before,after,min(before,1),min(after,1),
                       max(sub,default=0),max(prior,default=0),
                       float(words[i]=="with"),float(words[i]=="in"),
                       float(words[i]=="that"),seconds(words[i-1]),seconds(words[i])])
    values = np.column_stack([base,extras])
    duration = elapsed[-1]
    summary = [1,duration,min(duration,3),max(0,duration-4),len(words)/10,
               max(row[2] for row in extras),sum(map(len,words))/40]
    # Retain the mean lexical and syntactic evidence plus maximal subtree cues.
    lexical_width = len(lexical_features(words,2))
    return values,np.r_[summary,values[:,POSITION_FEATURES:].mean(0),base[:,lexical_width:].max(0)]


def estimate(values,summary,model):
    risk = expit(summary@np.asarray(model["risk"])/20)
    locations = softmax(values@np.asarray(model["location"])/20)
    index = int(locations.argmax())
    return float(risk),float(locations[index]),index+2


def introductory_boundary(words,parse):
    """Look for a prepositional introduction followed by a personal subject."""
    if len(words)<5:
        return None
    start = int(words[0] in ("and","but","yet","or"))
    if words[start] not in ("in for by to with towards during without before after at from "
                            "on under upon through over about of against beyond into as").split():
        return None
    subjects = ("i","we","you","she","he","it","they")
    if not any(w in subjects for w in words[start+3:-1]):
        return None
    tree = parse(tuple(words))
    for i in range(start+3,len(words)-1):
        if words[i] not in subjects:
            continue
        tag,head,relation = tree[i]
        if (tag!="PRON" or not relation.startswith("nsubj") or head<=i
                or tree[i-1][0] not in ("NOUN","PROPN")):
            continue
        markers = "which who whose that whether how what where when if whom why".split()
        if (any(t in ("VERB","AUX") for t,_,_ in tree[:i])
                or set(words[:i]).intersection(markers)):
            return None
        # A second subject may indicate a reduced relative clause after
        # the noun ("the letter I read yesterday there was ...").
        if any(rel=="expl" or rel.startswith("nsubj") for _,_,rel in tree[head+1:]):
            return None
        if sum(map(seconds,words[start:i]))>=1.4 and sum(map(seconds,words[i:]))>=.85:
            return i
    return None


def locate(text,parse,model):
    text,pauses = plan_breaks(text,parse,model)
    return text,set(pauses)


def plan_breaks(text,parse,model):
    """Use a comma for phrase planning and return the inferred word boundaries."""
    from inference.frontend.lexicon import phrase_parts
    from experiments.archive.speech import WORD

    parts = phrase_parts(text)
    total = 0
    cuts = {}
    intro = model.get("intro_ms")
    if intro is not None and (type(intro) is not int or not 50<=intro<=500):
        raise ValueError("Expected an introductory pause of 50 to 500 ms")
    for j,part in enumerate(parts):
        tokens = list(WORD.finditer(part))
        if len(tokens)>=4:
            words = [token.group() for token in tokens]
            if "layers" in model:
                from experiments.archive.break_net import cut
                index = cut(words,parse,model)
            else:
                risk,confidence,index = estimate(*design(words,parse),model)
                if not (risk>=CLAUSE_THRESHOLD and confidence>=LOCATION_THRESHOLD):
                    index = None
            duration = model.get("pause_ms",PAUSE_MS)
            if index is None and intro is not None:
                index = introductory_boundary(words,parse)
                duration = intro
            if index is not None:
                end = tokens[index-1].end()
                parts[j] = part[:end]+","+part[end:]
                cuts[total+index] = duration
        total += len(tokens)
    return "".join(parts),cuts


def learn(rows):
    risk = fit(np.stack([v for _,_,v,_ in rows]),np.array([max(y) for _,_,_,y in rows]))
    location = fit_locations([(x,y>=120) for _,x,_,y in rows if max(y)>=120],penalty=6.)
    return dict(tracks=sorted({t for t,_,_,_ in rows}),risk=risk.tolist(),location=location.tolist())


def train(corpus,parse):
    clauses = []
    for _ in observations(corpus,clauses=clauses,extract=lambda *_:None):
        pass
    if not clauses:
        raise ValueError("Expected aligned inventory clauses")
    rows = [(t,*design(words,parse),np.array(gaps[1:-1])) for t,words,gaps in clauses]
    selected = []
    for fold in range(5):
        model = learn([r for r in rows if r[0]%5!=fold])
        for track,values,summary,gaps in rows:
            if track%5==fold:
                risk,confidence,index = estimate(values,summary,model)
                if risk>=CLAUSE_THRESHOLD and confidence>=LOCATION_THRESHOLD:
                    selected.append((max(gaps),gaps[index-2]))
    if selected:
        any_gap,chosen = np.array(selected).T
        print(len(rows),len(selected),sum(any_gap>=120),sum(chosen>=120),np.median(chosen))
    return learn(rows)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    from experiments.archive.clause_syntax import parser

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("corpus",type=Path)
    args.add_argument("grammar",type=Path)
    args.add_argument("output",type=Path)
    options = args.parse_args()
    result = train(options.corpus,parser(options.grammar))
    with options.output.open("x") as stream:
        json.dump(result,stream,separators=(",",":"))
