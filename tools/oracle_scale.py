#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate register, clause and word pitch offsets on training recordings."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.oracle_render import (panel, target, word_clock, voiced_targets, WORK, load_network,
                                 vocoder, texture, blend, envelope, write_pcm, RATE)

SCALES = ("passage", "clause", "word")


def offsets(delta, active, groups):
    """Least-squares group shift, bounded before smoothing like the full oracle."""
    selected = groups[active]
    sums = np.bincount(selected, weights=delta[active])
    counts = np.bincount(selected)
    result = np.zeros_like(delta)
    result[active] = sums[selected]/counts[selected]
    return np.convolve(result.clip(-2, 2), [.1, .2, .4, .2, .1], mode="same")


def corrections(clock, silence, record, pitch, prob):
    words = word_clock(clock)
    ref, speech, hz, _ = target(record)
    active = (clock[:, 2] != silence) & (prob > .5)
    tone = voiced_targets(words, active, ref, hz*speech)
    delta = np.log(tone.clip(min=1)/194)*5-pitch
    lengths = [len(r[4]) for r in record[1]]
    clauses = np.repeat(np.arange(len(lengths)), lengths)
    for groups in (np.zeros_like(words), clauses[words], words):
        yield offsets(delta, tone > 0, groups)


@torch.inference_mode()
def run(root):
    records = panel()
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    net, decoder = load_network(state).cuda(), vocoder("cuda", state)
    silence = state["vocab"]["#"]
    for name in SCALES:
        (root/name).mkdir()
    for key, record in records.items():
        clock = np.load(root/"base"/(key+".npy"))
        x = torch.from_numpy(clock)[None].cuda()
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        _, _, p, v, _ = net(x, valid)
        for name, shift in zip(SCALES, corrections(clock, silence, record, p[0].cpu().numpy(),
                                                  v[0].sigmoid().cpu().numpy()), strict=True):
            y = x.clone()
            y[0, :, -3] += torch.from_numpy(shift).to(y)
            mel = net(y, valid)[0]
            wave = blend(decoder(mel), texture(net, record[2], y, mel))[0]
            gain = envelope(record[2], y, state["relative"])
            write_pcm((wave*gain if gain is not None else wave).cpu().numpy(), root/name/(key+".wav"), RATE)
    print("complete", len(records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
