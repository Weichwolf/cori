#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cache the final acoustic hidden state on aligned inventory sentence clocks."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.history_data import split
from experiments.neural.rhythm_data import WORK, load_network
from training.corpus.clause_batches import load
from training.corpus.splits import VALID


@torch.inference_mode()
def prepare(root):
    work = WORK/"dash-joins"
    units = json.loads((work/"clause-units.json").read_bytes())
    selected = {n: spans for n, spans in units.items()
                if int(n.split("-")[0]) not in VALID and split(n) != 2}
    held = {int(n.split("-")[0]) for n in selected if split(n) == 1}
    path = root/"units.json"
    path.write_text(json.dumps(selected))
    vocab, x, target, train, inner = load(work/"control-all", path, "cuda", held, work/"mel22",
                                          sentences=True, join_validation=True)
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    # Translate the limited inventory's phone IDs back to the parent vocabulary.
    mapping = torch.zeros(len(vocab)+1, dtype=torch.long, device="cuda")
    for phone, index in vocab.items():
        mapping[index] = state["vocab"][phone]
    x[:, :5] = mapping[x[:, :5].long()].half()
    net = load_network(state).cuda().eval()
    hidden = target.new_empty(len(target), state["width"])
    mel = torch.empty_like(target)
    captured = []
    hook = net.mel[0].register_forward_hook(lambda module, args, out: captured.append(out))
    groups = []
    for batches in (train, inner):
        groups.append({int(k): v.cpu() for k, v in batches.groups.items()})
        for width, spans in batches.groups.items():
            width = int(width)
            clock = torch.arange(width, device="cuda")
            for rows in spans.split(max(1, 12288//width)):
                start, length = rows.unbind(1)
                valid = clock < length[:, None]
                ids = (start[:, None]+clock).masked_fill(~valid, 0)
                # Discard recorded f0. Natural durations and phones are alignment diagnostics only.
                features = x[ids, :-1].float().masked_fill(~valid[..., None], 0)
                features = torch.cat([features[..., :-2], torch.zeros_like(features[..., :1]),
                                      features[..., -2:]], -1)
                z = net(features, valid)[0]
                hidden[ids[valid]] = captured.pop()[valid].half()
                mel[ids[valid]] = z[valid].half()
    hook.remove()
    for t in (hidden, mel, target):
        if not t.isfinite().all():
            raise ValueError("Nonfinite inventory cache")
    print("frames", [sum(int(g[:, 1].sum()) for g in part.values()) for part in groups])
    torch.save(dict(groups=groups, hidden=hidden.cpu(), mel=mel.cpu(), target=target.cpu(),
                    names=sorted(selected)), root/"data.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    prepare(cli.parse_args().root)
