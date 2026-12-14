# SPDX-License-Identifier: GPL-3.0-only
"""Compare six and seven books on a shared corrected dialogue clock."""

import argparse
from pathlib import Path

import torch

from experiments.neural.turn_register import (
    WORK, attributed_rows, corpus, errors, fit_packed, freeze, label, mixed, pack,
)
from inference.models.reading_turn_register import CUES, network
from inference.models.reading_dialogue import quoted


def restored():
    for row in mixed():
        if int(row[1].partition("-")[0]) < 400:
            yield row
    for book, start, stop in (("secret-agent-v2", 501, 511), ("seacole", 701, 715),
                              ("moving-pictures", 801, 821)):
        root = WORK/"catalog-92/sources"/book/"inventory"
        for name, units, text, held in corpus(root, root/"dialogue.json", 1):
            track = int(name.partition("-")[0])
            if not start <= track < stop:
                raise ValueError("Unexpected catalogue track")
            if held or track%5 == 3:
                continue
            q, _ = quoted(text)
            if any(q) and not all(q):
                yield str(root), name, units, text, q


def prepare(parent, folder):
    folder.mkdir(parents=True, exist_ok=True)
    freeze(parent, folder/"controls.pt", examples=restored())
    label(folder/"controls.pt", folder/"data.pt")


def folds(rows):
    """Share both evaluation folds, changing only the fitting chapters."""
    six, seven, dev, test = [], [], [], []
    for row in rows:
        track = row[0]
        if track%5 == 3:
            dev.append(row)
        elif track%5 == 2:
            test.append(row)
        else:
            seven.append(row)
            if track < 800:
                six.append(row)
    return six, seven, dev, test


@torch.inference_mode()
def compare(model, test):
    cfg = torch.load(model, weights_only=True, map_location="cpu")["word_accents"]["turn_register"]
    net = network(cfg["size"], cfg["width"]).cuda().eval()
    predictions = []
    for state in cfg["states"]:
        net.load_state_dict(state)
        predictions.append(.8*net(test[0][:, :cfg["size"]]).flatten())
    print(model, errors(torch.stack(predictions).mean(0), *test[1:]).tolist())


def fit(parent, folder, previous):
    torch.set_num_threads(1)
    rows = attributed_rows(torch.load(folder/"data.pt", weights_only=True), folder/"controls.pt")
    six, seven, dev, test = folds(rows)
    selection = pack(dev, attributed=True)
    check = pack(test, attributed=True)
    for name, train in (("six", six), ("seven", seven)):
        print(name, flush=True)
        fit_packed(parent, folder/name, pack(train, attributed=True), selection, check,
                   [("cue", 7+2*len(CUES), 16)])
    for subset in ([r for r in test if r[0] < 800], [r for r in test if r[0] >= 800]):
        data = pack(subset, attributed=True)
        print("parent", errors(torch.zeros_like(data[0][:, 0]), *data[1:]).tolist())
        for path in (previous, folder/"six/cue.pt", folder/"seven/cue.pt"):
            compare(path, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "fit"))
    cli.add_argument("parent", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--previous", type=Path, default=Path("local/turn-attribution/fit/cue.pt"))
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args.parent, args.folder)
    else:
        fit(args.parent, args.folder, args.previous)
