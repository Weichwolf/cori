# SPDX-License-Identifier: GPL-3.0-only
"""Freeze sentence gain comparisons and measure signed jumps against aligned readings."""

import argparse
from hashlib import sha256
import json
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

from experiments.evaluation.willows_panel import panel
from experiments.neural.sentence_levels import (
    RATE, WORK, level, network, observed, policy, read_lexicon, render, windows, words,
)
from training.corpus.alignment_io import read_tier


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def predictors(folder, parent):
    models = {}
    for path in sorted(folder.glob("w*.pt")):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint["parent"] != parent:
            raise ValueError("Level model requires its original reader")
        net = network(checkpoint["width"], checkpoint["size"])
        net.load_state_dict(checkpoint["net"])
        models[path.stem] = net.eval()
    if not models:
        raise ValueError("Missing fitted models")
    return models


def adjust(audio, gain):
    output = []
    for chunk, db in zip(audio, gain, strict=True):
        peak = np.max(np.abs(chunk.astype(float)))
        factor = min(10**(float(db)/20), 32000/max(peak, 1))
        output.append(np.rint(chunk*factor).astype(np.int16))
    return output


@torch.no_grad()
def freeze(data, parent, fit, output):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    models = predictors(fit, digest(parent))
    names = ["parent", "cap", *models]
    for name in names:
        (output/name).mkdir(parents=True)
    cases = {}
    for key, (_, _, text, expected) in data.items():
        pieces = windows(text, state)
        groups = [words(piece) for piece in pieces]
        if [word for group in groups for word in group] != expected:
            raise ValueError(f"Window text differs for {key}")
        audio = render(text, lexicon, state)
        _, features, kinds = observed(pieces, audio)
        if not kinds:
            continue
        x = torch.tensor([features], dtype=torch.float32)
        codes = torch.tensor([kinds])
        gains = {"parent": torch.zeros(len(audio)), "cap": policy(None, x, codes, threshold=1.)[0]}
        gains.update({name: policy(net, x, codes)[0] for name, net in models.items()})
        cases[key] = dict(counts=list(map(len, groups)), sizes=list(map(len, audio)), kinds=kinds,
                          gains={name: gain.tolist() for name, gain in gains.items()})
        for name, gain in gains.items():
            wavfile.write(output/name/f"{key}.wav", RATE, np.concatenate(adjust(audio, gain)))
    (output/"cases.json").write_text(json.dumps(cases, indent=2))
    (output/"text.json").write_text(json.dumps(data))
    files = {str(p.relative_to(output)): digest(p) for p in output.rglob("*") if p.is_file()}
    manifest = dict(files=files, parent=digest(parent), models=names,
                    weights={name: digest(fit/f"{name}.pt") for name in models})
    (output/"frozen.json").write_text(json.dumps(manifest, indent=2))
    print(output, len(cases), "frozen")


def score(output, reference):
    manifest = json.loads((output/"frozen.json").read_bytes())
    cases = json.loads((output/"cases.json").read_bytes())
    required = {"cases.json", "text.json"}
    required.update(f"{model}/{key}.wav" for model in manifest["models"] for key in cases)
    if not cases or set(manifest["files"]) != required:
        raise ValueError("Incomplete frozen panel")
    for path, expected in manifest["files"].items():
        if digest(output/path) != expected:
            raise ValueError(f"Changed render {path}")
    data = json.loads((output/"text.json").read_bytes())
    ranges = json.loads((reference/"reference-ranges.json").read_bytes())
    results = {}
    for key, row in cases.items():
        grid = reference/"grids/cori"/f"{key}.TextGrid"
        if key not in ranges or not grid.exists():
            raise ValueError(f"Missing alignment for {key}")
        aligned = [(a, b, word) for a, b, word in read_tier(grid, "words") if word]
        first = ranges[key]["start"]
        aligned = aligned[first:first+len(data[key][3])]
        if [w for _, _, w in aligned] != data[key][3]:
            raise ValueError(f"Unmatched text for {key}")
        rate, signal = wavfile.read(reference/"clips/cori"/f"{key}.wav")
        offsets = np.cumsum([0, *row["counts"]])
        bounds = [(round(aligned[i][0]*rate), round(aligned[j-1][1]*rate))
                  for i, j in zip(offsets, offsets[1:])]
        levels = {"original": [level(signal[a:b], rate) for a, b in bounds]}
        for name in manifest["models"]:
            rate, audio = wavfile.read(output/name/f"{key}.wav")
            if rate != RATE or len(audio) != sum(row["sizes"]):
                raise ValueError("PCM timing changed")
            chunks = np.split(audio, np.cumsum(row["sizes"])[:-1])
            levels[name] = [level(chunk, rate) for chunk in chunks]
        mask = np.array(row["kinds"]) == 1
        if mask.any():
            results[key] = dict(bounds=bounds, mask=mask.tolist(),
                                jumps={name: np.diff(db)[mask].tolist() for name, db in levels.items()})
    summarize(results, manifest["models"])
    (output/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return results


def summarize(results, models, baseline="parent"):
    draws = np.random.default_rng(1061).integers(len(results), size=(10000, len(results)))
    print(len(results), "passages")
    for name in ["original", *models]:
        changes, errors, deltas = [], [], []
        for row in results.values():
            jumps = row["jumps"]
            ref = np.array(jumps["original"])
            error = abs(jumps[name]-ref)
            changes.extend(jumps[name])
            errors.extend(error)
            deltas.append(error.mean()-abs(jumps[baseline]-ref).mean())
        interval = np.quantile(np.array(deltas)[draws].mean(1), [.025, .975])
        print(name, len(changes), "MAE, median jump, p90 jump, paired delta and CI",
              np.round([np.mean(errors), *np.percentile(np.abs(changes), [50, 90]),
                        np.mean(deltas), *interval], 3))


@torch.no_grad()
def modern(parent, fit, output):
    if torch.cuda.is_available():
        raise ValueError("Set CUDA_VISIBLE_DEVICES='' for the CPU benchmark")
    texts = [
        "The screen went black. Was the microphone still on? "
        "I could hear my own voice coming back through the speakers.",
        "“Wait!” she called. “That's the old address.” By then the taxi had already turned the corner.",
        "We agreed to move the meeting. We never agreed to cancel it. Could you send everyone the new link?",
    ]
    freeze({str(i): (0, i, t, words(t)) for i, t in enumerate(texts)}, parent, fit, output)
    state = torch.load(parent, weights_only=True, map_location="cpu")
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    net = predictors(fit, digest(parent))["w24-1062"]
    for text in texts:
        start = time.perf_counter()
        pieces = windows(text, state)
        audio = render(text, lexicon, state)
        split = time.perf_counter()
        _, features, kinds = observed(pieces, audio)
        x = torch.tensor([features], dtype=torch.float32)
        out = adjust(audio, policy(net, x, torch.tensor([kinds]))[0])
        print("Audio, render, correction (seconds)", sum(map(len, audio))/RATE,
              split-start, time.perf_counter()-split)
        for chunks in (audio, out):
            print(np.diff([level(chunk, RATE) for chunk in chunks]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("freeze")
    for field in ("book", "protocol", "parent", "fit", "output"):
        prep.add_argument(field, type=Path)
    prep.add_argument("--edition", required=True)
    bench = commands.add_parser("modern")
    for field in ("parent", "fit", "output"):
        bench.add_argument(field, type=Path)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("reference", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "freeze":
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            freeze(panel(args.book, args.edition, args.protocol), args.parent, args.fit, args.output)
    elif args.command == "modern":
        modern(args.parent, args.fit, args.output)
    else:
        score(args.output, args.reference)
