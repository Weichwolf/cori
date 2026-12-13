#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare sentence context and emphasis targets for internal pause prediction."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.breath_trials import fit, metrics, WORK, LEVELS
from inference.models.reading_semantics import score


@torch.inference_mode()
def parent_scores(bundle, groups, held, index):
    from experiments.neural.phrasing_data import inventory
    rows = []
    for name, valid, group in inventory(WORK/"dash-joins"):
        if not valid:
            continue
        prev = ""
        for a,_,_,_,words,mark,_ in group:
            if len(words) >= 4:
                rows.append((a, words, mark, prev))
            prev = mark
    if [(i,w) for i,w,_,_ in rows] != [index[k][1:] for k in groups[held].unique_consecutive()]:
        raise ValueError("Different comparison clocks")
    return torch.cat([score(rows[j:j+64],bundle) for j in range(0,len(rows),64)])


MODES = {"sentence":(96,2,0.),"emphasis":(96,2,.10),"wide":(192,3,.10),"light":(96,2,.025)}


def run(args):
    x,y,groups,held,index = torch.load(args.data, weights_only=True)
    state = torch.load(WORK/"paragraph/32/attention.pt", weights_only=True, map_location="cpu")
    baseline = parent_scores(state["boundaries"],groups,held,index)
    gaps = y[held,0]
    def report(scores):
        return metrics(scores,gaps,groups[held],.5,6)
    print("train/held/positive",len(x)-len(gaps),len(gaps),int((gaps>=120).sum()),report(baseline))
    args.output.mkdir()
    data = x.cuda(),y.cuda(),groups,held
    for name in args.modes:
        width, depth, emphasis = MODES[name]
        print(name,flush=True)
        states,scores = zip(*(fit(data,s,width,depth,True,8,emphasis) for s in args.seeds))
        for j,p in enumerate(torch.stack(scores).mean(0)):
            epoch = states[0][j][0]
            print(name,epoch,report(p),report(.5*(p+baseline)),flush=True)
            bundle = dict(sentence_context=True, semantic=True, levels=LEVELS, width=width,
                          depth=depth, states=[s[j][1] for s in states], seeds=args.seeds,
                          threshold=.5, spacing=6, extra=4 if emphasis else 0)
            torch.save(bundle,args.output/f"{name}{epoch}.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    cli.add_argument("--seeds",nargs="+",type=int,default=[492,493,494])
    run_args = cli.parse_args()
    torch.set_num_threads(1)
    run(run_args)
