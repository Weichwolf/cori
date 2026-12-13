#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Match inventory phone spectra to two clocks without transferring measured pitch."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.retime_freeze import WORK, load_network, panel, split
from inference.models.control_frames import expand
from inference.models.vocoder import RATE, STEP


def matches(predicted, actual, onset, labels, silence):
    """Require identical whole-word pronunciations, including repeated phones."""
    pw = predicted[:, 7].astype(int).cumsum()-1
    rw = onset.cumsum()-1
    if pw[-1] != rw[-1]:
        raise ValueError("Different word counts")
    for word in range(int(pw[-1])+1):
        a = np.flatnonzero((pw == word) & (predicted[:, 2] != silence))
        b = np.flatnonzero((rw == word) & (labels != "#"))
        if len(a) and np.array_equal(predicted[a, 2], actual[b]):
            yield from zip(a, b, strict=True)


def ranks(a, b):
    return np.floor((np.arange(a)+.5)*b/a).astype(int)


def map_phase(pred, ref):
    """Pair voiced ranks inside one phone. Exclude voicing disagreements at edges."""
    ids = ranks(len(pred), len(ref))
    keep = pred == ref[ids]
    voiced = np.flatnonzero(ref)
    if pred.any() and len(voiced):
        ids[pred] = voiced[ranks(int(pred.sum()), len(voiced))]
        keep[pred] = True
    return ids, keep


def reference(name, group, vocab):
    split(name)
    work = WORK/"dash-joins"
    start, stop = group[0][2], group[-1][3]
    with np.load(work/"control-all"/(name+".npz")) as ref:
        labels = ref["labels"][start:stop]
        onset = ref["onset"][start:stop]
        mel = np.load(work/"mel22"/(name+".npy"))
        t = np.floor(np.arange(len(mel))*100*STEP/RATE).astype(int)
        t = t.clip(max=len(ref["idx"])-1)
        idx = ref["idx"][t]-start
        voice = ref["f0"][t] > 0
    actual = np.array([vocab.get(p, -1) for p in labels])
    return labels, onset, actual, mel, idx, voice


def retime(x, pairs, idx):
    """Replace matched durations only. Retain predicted accent and all other phones."""
    starts = np.flatnonzero(x[:, -1] < -1+2/(7*np.exp(x[:, -2])))
    counts = np.diff(np.r_[starts, len(x)])
    aligned = counts.copy()
    cuts = np.searchsorted(idx, np.arange(idx.max()+2))
    spans = []
    for a, b in pairs:
        if b+1 >= len(cuts) or cuts[b] == cuts[b+1]:
            continue
        aligned[a] = cuts[b+1]-cuts[b]
        spans.append((a, slice(cuts[b], cuts[b+1])))
    z = expand(x[starts, :-2], aligned)
    boundaries = np.r_[0, aligned.cumsum()]
    for j, (n, m) in enumerate(zip(counts, aligned)):
        z[boundaries[j]:boundaries[j+1], -3] = x[starts[j]+ranks(m, n), -3]
    return [(x, np.r_[0, counts.cumsum()]), (z, boundaries)], spans


@torch.inference_mode()
def prepare(root):
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    net = load_network(state).eval().cuda()
    vocab = state["vocab"]
    cache = {}
    for j in range(3):
        for key, name, group, x in torch.load(root/f"x{j}.pt", weights_only=True, map_location="cpu"):
            if key in cache:
                raise ValueError("Duplicate passage")
            cache[key] = name, group, x.numpy()
    captures = []
    hook = net.mel[0].register_forward_hook(lambda module, args, out: captures.append(out))
    result = [[], []]
    for key, name, group, _, _ in panel():
        n, g, x = cache.pop(key)
        if (n, g) != (name, group):
            raise ValueError("Unexpected passage")
        labels, onset, actual, mel, idx, voice = reference(name, group, vocab)
        first = x[:, -1] < -1+2/(7*np.exp(x[:, -2]))
        pairs = matches(x[first], actual, onset, labels, vocab["#"])
        clocks, spans = retime(x, pairs, idx)
        for rows, (features, ends) in zip(result, clocks):
            inputs = torch.from_numpy(features)[None].cuda()
            base, _, _, logits, _ = net(inputs, torch.ones(inputs.shape[:2], device="cuda", dtype=torch.bool))
            voiced = logits[0].cpu().numpy() > 0
            hidden = captures.pop()[0].half().cpu()
            targets = np.zeros((len(features), 80), np.float16)
            phase = np.zeros_like(targets)
            flags = np.zeros((len(features), 3), bool)
            flags[:, 0] = features[:, 2] != vocab["#"]
            for j, source in spans:
                dest = slice(ends[j], ends[j+1])
                y = mel[source]
                ids, keep = map_phase(voiced[dest], voice[source])
                targets[dest] = y[ranks(dest.stop-dest.start, len(y))]
                phase[dest] = y[ids]
                flags[dest, 1] = True
                flags[dest, 2] = keep
            rows.append((name, hidden, base[0].half().cpu(), torch.from_numpy(targets),
                         torch.from_numpy(phase), torch.from_numpy(flags)))
    hook.remove()
    if cache:
        raise ValueError("Unexpected extra passages")
    for label, rows in zip(("text", "aligned"), result):
        for group in (0, 1):
            flags = torch.cat([r[-1] for r in rows if split(r[0]) == group])
            print(label, group, len(flags), flags.sum(0))
        torch.save(rows, root/f"{label}.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    prepare(cli.parse_args().root)
