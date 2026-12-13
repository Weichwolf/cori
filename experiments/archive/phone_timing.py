# SPDX-License-Identifier: GPL-3.0-only
"""Store the position of the phone boundary between adjacent recorded centres."""

from experiments.archive.bank import RATE

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def encode(units, positions):
    result = []
    for unit in units:
        if unit.get("nucleus") or unit.get("inhale"):
            continue
        cuts = positions[unit["file"]]
        if len(cuts)!=len(unit["phones"])-1 or any(not 0<=v<=1 for v in cuts):
            raise ValueError("Invalid phone boundaries")
        result.extend(ALPHABET[round(v*63)] for v in cuts)
    return "".join(result)


def attach(units, encoded, weight):
    cursor = 0
    for unit in units:
        if unit.get("nucleus") or unit.get("inhale"):
            continue
        stop = cursor+len(unit["phones"])-1
        if stop>len(encoded):
            raise ValueError("Missing phone boundaries")
        unit["fractions"] = [ALPHABET.index(c)/63 for c in encoded[cursor:stop]]
        unit["boundary_weight"] = weight
        cursor = stop
    if cursor!=len(encoded):
        raise ValueError("Unexpected extra phone boundaries")


def boundary_error(unit, durations, start):
    """Penalize deviations of recorded phone halves from the predicted durations."""
    marks = [0,*unit.get("anchors",[]),unit["stop"]-unit["start"]]
    cost = 0.
    for j,(a,b,f) in enumerate(zip(marks[:-1],marks[1:],unit["fractions"],strict=True),start):
        for actual,wanted in ((f*(b-a),durations[j]/2),((1-f)*(b-a),durations[j+1]/2)):
            cost += max(0,abs(actual-wanted)-.008*RATE)/(.04*RATE)
    return cost*unit["boundary_weight"]


def locate(corpus, units):
    """Recover phone ends from inventory grids in original recording coordinates."""
    from collections import defaultdict
    import json
    from experiments.archive.bank import CLAUSE_EDGE_SECONDS
    from inference.frontend.text import SILENCE, phone
    from training.corpus.alignment_io import read_tier
    from experiments.archive.phone_envelope import RESERVED

    groups = defaultdict(list)
    for unit in units:
        if not unit.get("inhale") and not unit.get("nucleus"):
            groups[unit["track"],unit["source_start"]].append(unit)
    positions = {}
    edge = round(CLAUSE_EDGE_SECONDS*RATE)
    for clip in json.loads((corpus/"clips.json").read_bytes()):
        track = clip["track"]
        if clip["role"]!="inventory" or track in RESERVED:
            raise ValueError("Expected training-only clips")
        origin = round(RATE*clip["offset_seconds"])
        grid = corpus/"textgrids"/(clip["id"]+".TextGrid")
        seq = [(origin+round(a*RATE),origin+round(b*RATE),phone(p))
               for a,b,p in read_tier(grid,"phones")]
        for i,(a,b,_) in enumerate(seq):
            for start in {(a+b)//2,a,max(a,b-edge)}:
                for unit in groups.get((track,start),()):
                    n = len(unit["phones"])
                    data = seq[i:i+n]
                    if len(data)!=n:
                        continue
                    if [t[2] for t in data]!=unit["phones"] and not unit.get("lexemes"):
                        continue
                    anchors = [start,*[start+k for k in unit.get("anchors",[])],unit["source_stop"]]
                    cuts = [(data[j][1]-x)/(y-x) for j,(x,y) in enumerate(zip(anchors,anchors[1:]))]
                    if all(0<=f<=1 for f in cuts):
                        positions[unit["file"]] = cuts
    for candidates in groups.values():
        for unit in candidates:
            if unit["file"] in positions:
                continue
            # Missing silence transitions can be single half-phone fallbacks.
            labels = unit["phones"]
            if len(labels)!=2 or SILENCE not in labels:
                raise ValueError(f"Unmatched recording for {unit['file']}")
            positions[unit["file"]] = [float(labels[-1]==SILENCE)]
    return positions


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--weight",type=float,default=0.)
    args = parser.parse_args()
    units = json.loads((args.bank/'bank.json').read_bytes())["units"]
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    model["phone_boundaries"] = encode(units,locate(args.corpus,units))
    model["boundary_weight"] = args.weight
    with args.output.open("x") as stream:
        json.dump(model,stream,ensure_ascii=False,separators=(",",":"))
