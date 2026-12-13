#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Summarize the current uncorrected reader on training inventory passages only."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import WORK, records, VALID
from experiments.neural.predicted_clock import predict_controls, word_clock, check
from inference.cli import frame_inputs, load_network, read_lexicon
from inference.models.reading_prominence import summarize
from inference.models.vocoder import STEP, RATE


def training(name):
    track = int(name.split("-")[0])
    check(dict(track=track, id=name, role="inventory"))
    if track in VALID:
        raise ValueError("Development clip in rhythm training")


@torch.inference_mode()
def prepare(index, shards, singles=False):
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    state.pop("prominence")
    state.pop("cadence")
    net = load_network(state)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    silence = state["vocab"]["#"]
    frozen, frames, buckets = [], [], defaultdict(list)
    offset = 0
    passages = records(WORK/"dash-joins", training=True, transitions=not singles, singles=singles)
    for n, (name, group, text, flags) in enumerate(passages):
        if n % shards != index:
            continue
        training(name)
        x = frame_inputs(net, text, lex, state)[0].numpy()
        words = word_clock(x)
        if words[-1]+1 != len(flags):
            raise ValueError("Clock mismatch")
        first = x[:, -1] < -1+2/(7*np.exp(x[:, -2]))
        phones = np.bincount(words[first & (x[:, 2] != silence)], minlength=len(flags))
        frozen.append((name, group, words, phones, offset))
        buckets[(len(x)+31)//32*32].append((offset, len(x)))
        frames.append(x.astype(np.float16))
        offset += len(x)
        if len(frozen) % 500 == 0:
            print("frozen", len(frozen), flush=True)
    ids = {k: torch.tensor(v, device="cuda") for k, v in buckets.items()}
    x = torch.from_numpy(np.concatenate(frames)).cuda()
    generated = predict_controls(net.cuda(), x, [ids]).cpu().numpy()
    speech = (x[:, 2] != silence).cpu().numpy()
    output = []
    for name, group, words, phones, pos in frozen:
        span = slice(pos, pos+len(words))
        pred = summarize(words, speech[span], generated[span, 0], generated[span, 1] > .5, 1000*STEP/RATE)
        a, b, i, j = group[0][0], group[-1][1], group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as ref:
            idx = ref["idx"][a:b]
            labels = ref["onset"][i:j].cumsum()[idx-i]-1
            hz = ref["f0"][a:b]
            real = summarize(labels, ref["labels"][idx] != "#", 5*np.log(hz.clip(min=1)/194), hz > 0, 10)
        rows = torch.tensor(np.column_stack([pred, real, phones]), dtype=torch.float32)
        output.append((name, [(r[4], r[5]) for r in group], rows))
    print("passages", len(output), "words", sum(len(r) for _, _, r in output))
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--index", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--singles", action="store_true", help="Only one-clause passages")
    args = cli.parse_args()
    if not 0 <= args.index < args.shards:
        cli.error("Invalid shard index")
    torch.set_num_threads(1)
    torch.save(prepare(args.index, args.shards, args.singles), args.path)
