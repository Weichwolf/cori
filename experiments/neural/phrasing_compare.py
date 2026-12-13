#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Combine independent runs and inspect changes on long intact clauses."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.phrasing_trials import WORK, parent_scores, metrics
from inference.models.reading_semantics import estimate
from inference.models.reading_breaths import select


def combine(folders, epoch, parent=False):
    bundles = [torch.load(folder/f"wide{epoch}.pt", weights_only=True, map_location="cpu")
               for folder in folders]
    config = dict(bundles[0], states=sum([b["states"] for b in bundles], []),
                  seeds=sum([b["seeds"] for b in bundles], []))
    if parent:
        config["parent"] = parent
    return config


@torch.inference_mode()
def compare(args):
    x,y,groups,held,index = torch.load(args.data, weights_only=True)
    state = torch.load(WORK/"paragraph/32/attention.pt", weights_only=True, map_location="cpu")
    baseline = parent_scores(state["boundaries"],groups,held,index)
    gaps,group = y[held,0],groups[held]
    keys, length = group.unique_consecutive(return_counts=True)
    lengths = length.tolist()
    probs = {"base":baseline}
    args.output.mkdir()
    for epoch in [2,4,6,8]:
        config = combine(args.folders, epoch)
        p = estimate(x[held], lengths, config)
        for mode,prob in (("joint",p),("blend",.5*(p+baseline))):
            key = mode+str(epoch)
            probs[key] = prob
            print(key,metrics(prob,gaps,group,.5,6))
            if epoch == 4:
                folder = args.output/mode
                folder.mkdir()
                if mode == "blend":
                    config = dict(config,parent=state["boundaries"])
                torch.save(dict(state,boundaries=config),folder/"attention.pt")
    for i,k in enumerate(keys):
        name,start,words = index[k]
        if len(words) < 18:
            continue
        changes = {}
        for key in ("base","joint4","blend4"):
            values = select(probs[key].split(lengths)[i],.5,6)
            changes[key] = {j+2:round(ms) for j,ms in values.items()}
        ref = {j+2:int(ms) for j,ms in enumerate(gaps.split(lengths)[i]) if ms>=120}
        if ref or any(changes.values()):
            print(name,start,ref,changes," ".join(words))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("folders",nargs="+",type=Path)
    torch.set_num_threads(1)
    compare(cli.parse_args())
