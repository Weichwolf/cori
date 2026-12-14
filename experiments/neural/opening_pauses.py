# SPDX-License-Identifier: GPL-3.0-only
"""Learn when a short comma-delimited sentence opening calls for a pause."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.spectral_clock import digest
from experiments.neural.word_label_trials import WORK, corpus
from inference.models.reading_dialogue import quoted
from inference.models.reading_gaps import boundaries, clauses, median
from inference.models.reading_joins import HOP
from inference.models.reading_punctuation import features, network, sentence_pair


def quote_edges(original):
    """Map typographic quotation state to each original inventory clause boundary."""
    from experiments.neural.paragraph_playback import records

    edges = {}
    for name, group, _, flags in records(original, training=True, transitions=True):
        index = 0
        for unit in group[:-1]:
            index += len(unit[4])
            edges[name, unit[2]] = flags[index-1:index+1].astype(bool).tolist()
    return edges


def candidates(transcript_quotes=False):
    sources = WORK/"catalog-92/sources"
    original = WORK/"dash-joins"
    restored = {} if transcript_quotes else quote_edges(original)
    for root in (original, sources/"secret-agent-v2/inventory", sources/"seacole/inventory"):
        manifest = root/"four-books/clips.json" if root == original else root/"clips.json"
        for name, units, text, held in corpus(root, manifest, 1):
            track = int(name.partition("-")[0])
            if held or len(units) < 2 or units[0][5] != "," or len(units[0][4]) > 4:
                continue
            parts = list(clauses(text, complete=True))
            if parts != [(u[4], u[5]) for u in units]:
                raise ValueError("Changed inventory words")
            i, _, raw = next(boundaries(text))
            if root == original and not transcript_quotes:
                flags = restored[name, units[0][2]]
            else:
                quote_flags, _ = quoted(text)
                flags = quote_flags[i-1:i+1]
            with np.load(root/"control-all"/f"{name}.npz") as target:
                idx = target["idx"][units[0][0]:units[1][1]]
                speech = target["labels"][idx] != "#"
            edge = units[0][3]
            left = np.flatnonzero(speech & (idx < edge))[-1]
            right = np.flatnonzero(speech & (idx >= edge))[0]
            yield track, parts[0][0], flags, raw, sentence_pair(parts, 0), (right-left-1)*10


@torch.no_grad()
def prepare(parent, output, transcript_quotes=False):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    cfg = state["gaps"]
    tracks, words, flags, raw, pairs, target = zip(*candidates(transcript_quotes), strict=True)
    x = features(raw, pairs, "cuda")[:, :cfg["size"]].contiguous()
    net = network(cfg["size"], cfg["width"]).cuda().eval()
    estimates = []
    for weights in cfg["states"]:
        net.load_state_dict(weights)
        estimates.append(net(x).softmax(-1))
    prob = torch.stack(estimates).mean(0).cpu()
    y = torch.tensor(target).float()
    base = (median(prob)/HOP).round()*HOP
    tracks = torch.tensor(tracks)
    fold = torch.where(tracks%5 == 2, 2, (tracks%5 == 3).long())
    print("counts", fold.bincount(), flush=True)
    for length in (1, 2, 3, 4):
        mask = (fold == 0) & torch.tensor([len(w) == length for w in words])
        p, q = base[mask], y[mask]
        print(length, len(p), p.median().item(), q.median().item(),
              int(((p<100)&(q>=200)).sum()), int(((p>=200)&(q<100)).sum()), flush=True)
    torch.save(dict(parent=digest(parent), tracks=tracks, words=words, flags=flags, x=x.cpu(),
                    prob=prob, base=base, target=y, fold=fold), output)


def metrics(p, y):
    miss = ((p < 100) & (y >= 200)).float()
    extra = ((p >= 200) & (y < 100)).float()
    return [float((p-y).abs().mean()), int(miss.sum()), int(extra.sum()),
            float(((p-y).abs()+200*(miss+extra)).mean())]


def fit(parent, cache, output):
    from collections import Counter
    from inference.models.reading_opening_pauses import cues, inputs, network, corrected

    data = torch.load(cache, weights_only=True, map_location="cpu")
    if data["parent"] != digest(parent):
        raise ValueError("Gap predictor mismatch")
    state = torch.load(parent, weights_only=True, map_location="cpu")
    output.mkdir(parents=True)
    fold = data["fold"]
    counts = Counter(w[0] for w, f in zip(data["words"], fold, strict=True) if f == 0)
    vocab = sorted(w for w, count in counts.items() if count >= 6)
    local = torch.tensor([cues(w, q, vocab) for w, q in zip(data["words"], data["flags"], strict=True)])
    train, dev, test = [torch.where(fold == i)[0].cuda() for i in range(3)]
    y, prob = data["target"].cuda(), data["prob"].cuda()
    base = median(prob)
    report = {"parent": [metrics(data["base"][fold == i], data["target"][fold == i]) for i in range(3)]}
    print(report, flush=True)
    for mode, width in (("local", 24), ("context", 48)):
        x = inputs(prob, local.cuda(), data["x"].cuda() if mode == "context" else None)
        states, runs, predictions = [], {}, []
        for seed in (1091, 1092, 1093):
            torch.manual_seed(seed)
            model = network(x.shape[1], width).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            rng = torch.Generator(device="cuda").manual_seed(seed)
            start = time.monotonic()
            curve, best = {}, float("inf")
            for step in range(1, 501):
                ids = train[torch.randint(len(train), (128,), device="cuda", generator=rng)]
                pred = corrected(base[ids], model.train()(x[ids]))
                error = F.smooth_l1_loss(pred/100, y[ids]/100, beta=.3)
                # Penalize a prediction crossing the opposite end of the 100–200 ms margin.
                short = (y[ids] < 100)*F.softplus((pred-200)/35)
                long = (y[ids] >= 200)*F.softplus((100-pred)/35)
                loss = error+.35*(short+long).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step in (25, 75, 150, 300, 500):
                    with torch.no_grad():
                        delta = model.eval()(x[dev])
                        p = (corrected(base[dev], delta)/HOP).round()*HOP
                        curve[step] = metrics(p, y[dev])
                    if curve[step][-1] < best:
                        best, selected = curve[step][-1], step
                        weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            states.append(weights)
            runs[seed] = dict(selected=selected, curve=curve, seconds=time.monotonic()-start)
            model.load_state_dict(weights)
            with torch.no_grad():
                predictions.append(model.eval()(x))
        pred = (corrected(base, torch.stack(predictions).mean(0))/HOP).round()*HOP
        scores = [metrics(pred[i], y[i]) for i in (train, dev, test)]
        print(mode, scores, flush=True)
        report[mode] = dict(runs=runs, scores=scores)
        config = dict(vocabulary=vocab, width=width, context=mode == "context", states=states)
        torch.save(dict(state, gaps=dict(state["gaps"], opening=config)), output/f"{mode}.pt")
    (output/"fit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="action", required=True)
    for action, fields in (("prepare", ("parent", "output")), ("fit", ("parent", "cache", "output"))):
        parser = cmd.add_parser(action)
        if action == "prepare":
            parser.add_argument("--transcript-quotes", action="store_true")
        for name in fields:
            parser.add_argument(name, type=Path)
    args = vars(cli.parse_args())
    torch.set_num_threads(1)
    (prepare if args.pop("action") == "prepare" else fit)(**args)
