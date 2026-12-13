#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover original quote spans and fit dialogue-specific prosody on inventory text."""

import argparse
import json
from pathlib import Path
import re
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.peak_trials import WORK, indices, features, examples, SentencePitch
from experiments.neural.predicted_clock import passages, check, VALID
from inference.frontend.clauses import clauses
from training.corpus.corpus_split import TRACK_OFFSETS, EXCLUDED


def restore(source, clips, *, reopenings=False):
    """Map original typographic quotes through the original ASCII normalizer."""
    from training.corpus.prepare_corpus import clean
    from inference.frontend.text import WORD, chunks
    marked = clean(source.replace("“", "\x01").replace("”", "\x02"))
    plain = marked.replace("\x01", "").replace("\x02", "")
    # Index quote events against the historical transcript. A stripped em dash
    # and quote can even fall inside a single merged alignment token.
    events = []
    removed = 0
    inside = False
    for match in re.finditer('["\x01\x02]', marked):
        symbol = match.group()
        inside = not inside if symbol == '"' else symbol == "\x01"
        events.append((match.start()-removed, inside))
        removed += int(symbol != '"')
    cursor = pos = 0
    inside = False
    for clip in clips:
        text = clip["text"]
        splits = set(clip.get("splits", ()))
        original = text
        width = clip.get("split_width", 1)
        for i in sorted(splits, reverse=True):
            at = i+width*sum(j < i for j in splits)
            if original[at:at+width] != (" " if width == 1 else ", "):
                raise ValueError("Missing restored separator")
            original = original[:at]+original[at+width:]
        start = plain.index(original, cursor)
        cursor = start+len(original)
        flags, reopened = [], []
        for token in WORD.finditer(text):
            offset = token.start()
            for i in sorted(splits):
                offset -= width*int(i < offset)
            was_inside = inside
            closed = False
            while pos < len(events) and events[pos][0] <= start+offset:
                inside = events[pos][1]
                closed |= not inside
                pos += 1
            count = len(WORD.findall(chunks(token.group())))
            if count:
                flags.extend([inside]*count)
                reopened.extend([was_inside and closed and inside]+[False]*(count-1))
        yield clip["id"], (flags, reopened) if reopenings else flags


def masks(work, parts, *, reopenings=False):
    from training.corpus.prepare_corpus import book_chapters, BOOKS
    clips = json.loads((work/"four-books/clips.json").read_bytes())
    for clip in clips:
        check(clip)
    flags = {}
    for book, offset in TRACK_OFFSETS.items():
        root = work if not offset else work/"additional"/book
        source = (root/"source"/BOOKS[book][3]).read_text(encoding="utf-8-sig")
        for track, text in enumerate(book_chapters(source, book), offset+1):
            if track not in EXCLUDED:
                flags.update(restore(text, [c for c in clips if c["track"] == track],
                                         reopenings=reopenings))
    texts = {c["id"]: c["text"] for c in clips}
    units = json.loads((work/"clause-units.json").read_bytes())
    result, starts, seen = [], [], []
    for name, rows in sorted(units.items()):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        tokens = list(clauses(texts[name], complete=True))
        labels = flags[name]
        if reopenings:
            labels, renewed = labels
        if len(labels) != sum(len(words) for words, _ in tokens):
            raise ValueError(f"Quote count mismatch for {name}")
        i = start = 0
        for passage in passages(rows):
            previous = ""
            for _, _, _, _, words, mark, _ in passage:
                while tokens[i] != (words, mark):
                    start += len(tokens[i][0])
                    i += 1
                seen.append((words, mark, previous, track in VALID))
                result.extend(labels[start:start+len(words)])
                if reopenings:
                    starts.extend(renewed[start:start+len(words)])
                previous = mark
                start += len(words)
                i += 1
    if seen != parts:
        raise ValueError("Predicted inventory and dialogue units differ")
    return (torch.tensor(result), torch.tensor(starts)) if reopenings else torch.tensor(result)


def loss(rows, scores, weight):
    from torch.nn import functional as F
    active = rows[..., 10] > 0
    keep = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2) & active[..., None]
    pitch = rows[..., 1:3]+.5*scores[..., 1:]
    target = rows[..., 6:8]
    times = rows[..., 0]*torch.exp(.2*scores[..., 0])
    ratio = (rows[..., 5].clamp_min(1)/rows[..., 0].clamp_min(1)).log()
    timing = F.smooth_l1_loss(.2*scores[..., 0], ratio, reduction="none", beta=.10)
    error = F.smooth_l1_loss(pitch, target, reduction="none", beta=.25)
    def avg(x, mask):
        return (x*mask).sum()/mask.sum().clamp_min(1)
    count = keep.sum((1, 2))
    def spread(x):
        mean = (x*keep).sum((1, 2))/count.clamp_min(1)
        return (((x-mean[:, None, None]).square()*keep).sum((1, 2))/count.clamp_min(1)+.0001).sqrt()
    a, b = spread(pitch), spread(target)
    width = avg((a-b).abs(), count >= 6)
    reset_mask = keep[:, 1:, 0] & keep[:, :-1, 1]
    reset = (pitch-target)[:, 1:, 0]-(pitch-target)[:, :-1, 1]
    stats = [avg((pitch-target).abs(), keep), width, avg(a, count >= 6),
             avg(b, count >= 6), avg(reset.abs(), reset_mask)]
    cents = torch.stack(stats)*(240/torch.log(rows.new_tensor(2.)))
    mae = avg((times-rows[..., 5]).abs(), active)
    return avg(error, keep)+weight*width+2*avg(timing, active), torch.cat((cents, mae[None]))


@torch.no_grad()
def parent_scores(config, x, groups):
    net = SentencePitch(config["width"], config["depth"]).cuda().eval()
    result = x.new_zeros(len(x), 2)
    for state in config["states"]:
        net.load_state_dict(state)
        for ids in groups.split(192):
            valid = ids >= 0
            result[ids[valid]] += net.corrections(x[ids], valid)[valid]/len(config["states"])
    return result


MODES = {"word": (48, 0, 0.), "local": (64, 2, 0.), "range": (64, 2, 1.),
         "wide": (128, 3, 1.), "arc": (64, 2, 2.5), "bold": (64, 2, 4.)}


def run(parts, rows, flags, x, state, args):
    from inference.models.reading_dialogue import Dialogue
    from training.fit.sentence_pitch import fit
    train, held = indices(parts, "cuda")
    rows, flags, x = rows.cuda(), flags.cuda(), x.cuda()
    parent = parent_scores(state["prominence"], x, torch.cat([train, held]))
    x = torch.cat((x, parent, flags[:, None]), 1)
    rows[:, 1:3] += .5*parent
    rows = torch.cat((rows, flags[:, None]), 1)
    valid = held >= 0
    y = rows[held].masked_fill(~valid[..., None], 0)
    zero = torch.zeros_like(y[..., :3])
    print("quoted", loss(y, zero, 0)[1].tolist())
    narrative = y.clone()
    narrative[..., 10] = valid & (y[..., 10] == 0)
    print("unquoted", loss(narrative, zero, 0)[1].tolist())
    train = train[((train >= 0) & flags[train]).any(-1)]
    args.output.mkdir()
    torch.set_float32_matmul_precision("high")
    for mode in args.modes:
        width, depth, weight = MODES[mode]
        print(mode, flush=True)
        models, curves = zip(*(fit(x, rows, train, held, width, depth, weight, seed, args.epochs,
                                   loss_fn=loss, factory=Dialogue) for seed in args.seeds))
        mean = torch.stack(curves).mean(0)
        criterion = mean[:, 0]+.5*mean[:, 1]+.25*mean[:, 4]+mean[:, 5]
        best = int(criterion[1:].argmin())+1
        config = dict(width=width, depth=depth, states=[m[best][1] for m in models],
                      seeds=args.seeds, epoch=models[0][best][0])
        with torch.no_grad():
            net = Dialogue(width, depth).cuda().eval()
            pred = []
            for weights in config["states"]:
                net.load_state_dict(weights)
                pred.append(net(x[held], valid))
            score = loss(y, torch.stack(pred).mean(0), weight)[1]
            print("chosen", mode, config["epoch"], score.cpu().numpy().round(3), flush=True)
        folder = args.output/mode
        folder.mkdir()
        torch.save(dict(state, prominence=dict(state["prominence"], dialogue=config)), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[459, 460])
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("Expected positive epochs")
    torch.set_num_threads(1)
    state = torch.load(WORK/"punctS/selected/attention.pt", weights_only=True, map_location="cpu")
    parts, rows = examples({k: v for k, v in state.items() if k != "prominence"})
    run(parts, rows, masks(WORK, parts), features(parts, rows.cuda(), False), state, args)
