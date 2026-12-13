#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare ordinary and checked word pitch labels on the same text-only clock."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import sys
import time

import numpy as np
import parselmouth
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cori import WORK, extend_uk, frame_inputs, load_network, read_lexicon
from bank import VOWELS, WORD
from control_clause import clauses
from control_data import check
from control_net import VALID
from reading_dialogue import quote_structure
from reading_prominence import WIDTH
from reading_shape import membership
from reading_word_accent import WordAccent, word_inputs
from tools.dialogue_scripts import insert
from tools.predicted_clock import passages

CENTS = 240/np.log(2)


def corpus(root, manifest, stride):
    by_name = {r["id"]: r for r in json.loads(manifest.read_bytes())}
    units = json.loads((root/"clause-units.json").read_bytes())
    for index, (name, rows) in enumerate(sorted(units.items())):
        row = by_name[name]
        check(row)
        held = row["track"] in VALID
        if not held and index % stride:
            continue
        # Require the raw clip transcript to account for each stored clause.
        transcript = list(clauses(row["text"], complete=True))
        tokens = [w for words, _ in transcript for w in words]
        flags, _, reopen = quote_structure(row["text"])
        if len(tokens) != len(flags):
            continue
        starts = np.cumsum([0]+[len(words) for words, _ in transcript])
        matched = {}
        cursor = 0
        for unit in rows:
            words, mark = unit[4:6]
            while cursor < len(transcript) and (words, mark) != transcript[cursor]:
                cursor += 1
            if cursor == len(transcript):
                break
            matched[unit[0]] = cursor
            cursor += 1
        for span in passages(rows):
            complete = []
            for index, unit in enumerate(span):
                complete.append(unit)
                if unit[5] in ".!?" or index == len(span)-1:
                    first = complete[0][0]
                    end = complete[-1][0]
                    length = sum(len(u[4]) for u in complete)
                    if 4 <= length <= 60 and first in matched and end in matched:
                        a, b = starts[matched[first]], starts[matched[end]+1]
                        if b-a == length:
                            plain = " ".join(" ".join(u[4])+u[5] for u in complete)
                            if len(WORD.findall(plain)) != length:
                                raise ValueError(f"Unexpected word boundary in {name}")
                            text = insert(plain, flags[a:b], [j in reopen for j in range(a, b)])
                            yield name, complete, text, held
                    complete = []


def checked_pitch(freq, x, idx, labels):
    pitch = parselmouth.Sound(x, 16000).to_pitch_cc(time_step=.01, pitch_floor=75, pitch_ceiling=420)
    ids = np.rint(((np.arange(len(freq))+.5)/100-pitch.x1)/pitch.dx).astype(int)
    other = pitch.selected_array["frequency"][ids.clip(0, pitch.n_frames-1)]
    close = (other > 0) & (freq > 0)
    close &= np.abs(1200*np.log2(other.clip(min=1)/freq.clip(min=1))) <= 70
    same_phone = np.r_[False, idx[1:] == idx[:-1]] & np.r_[idx[1:] == idx[:-1], False]
    return close & same_phone & np.isin(labels[idx], tuple(VOWELS))


def labels(name, rows, source):
    idx, onset = source["idx"], source["onset"]
    phones, f0 = source["labels"], source["f0"]
    speech = phones[idx] != "#"
    checked = checked_pitch(f0, source["x"], idx, phones)
    pitch = 5*np.log(f0.clip(min=1)/194)
    for units, length in rows:
        a, i = units[0][0], units[0][2]
        b, j = units[-1][1], units[-1][3]
        words = onset[i:j].cumsum()[idx[a:b]-i]-1
        if words[-1]+1 != length:
            raise ValueError(f"Label dimensions differ in {name}")
        valid = (words >= 0) & speech[a:b] & (f0[a:b] > 0)
        result = np.zeros((length, 4), dtype=np.float32)
        for word in range(length):
            mask = valid & (words == word)
            core = mask & checked[a:b]
            for offset, subset in enumerate((mask, core)):
                if subset.any():
                    result[word, offset] = pitch[a:b][subset].mean()
                    result[word, offset+2] = subset.sum()
        yield torch.from_numpy(result)


@torch.inference_mode()
def prepare(args):
    raw = args.model.read_bytes()
    parent = torch.load(args.model, map_location="cpu", weights_only=True)
    net = load_network(parent).cuda().eval()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    specs = [(WORK/"dash-joins", WORK/"dash-joins/four-books/clips.json", args.stride),
             (args.inventory, args.inventory/"clips.json", 1)]
    ledgers = [(root, list(corpus(root, manifest, stride))) for root, manifest, stride in specs]
    missing = sorted({word for _, ledger in ledgers for _, part, _, _ in ledger
                      for unit in part for word in unit[4] if word not in lex})
    extend_uk(lex, missing)
    results = []
    for root, ledger in ledgers:
        for index, (name, units, text, held) in enumerate(ledger):
            frames = frame_inputs(net, text, lex, parent, streaming=True)[0].numpy()
            x, base, _, lengths = word_inputs(net, frames, text, parent["vocab"]["#"])
            if lengths != [len(x)]:
                raise ValueError(f"Expected one sentence in {name}")
            results.append((str(root), name, units, held, x.half().cpu(), base.cpu()))
            if index % 500 == 0:
                print(root.name, "frozen text controls", index, "/", len(ledger), flush=True)
    torch.save(dict(rows=results, parent=sha256(raw).hexdigest()), args.output)


def join(path, output):
    cache = torch.load(path, weights_only=True, map_location="cpu")
    result = []
    for (root, name), items in groupby(cache["rows"], key=lambda r: r[:2]):
        rows = [(units, held, x, base) for _, _, units, held, x, base in items]
        with np.load(Path(root)/"control-all"/(name+".npz")) as data:
            targets = labels(name, [(units, len(x)) for units, _, x, _ in rows], data)
            for (_, held, x, base), target in zip(rows, targets, strict=True):
                result.append((held, name, x, base, target))
    torch.save(dict(rows=result, parent=cache["parent"]), output)
    for held in (False, True):
        target = torch.cat([r[-1] for r in result if r[0] == held])
        broad, core = (target[:, 2:] >= 2).T
        both = target[broad & core, :2]
        distance = (both[:, 0]-both[:, 1]).abs()*CENTS
        print("validation" if held else "training", "sentences", sum(r[0] == held for r in result),
              "words", len(target), "ordinary", int(broad.sum()), "checked", int(core.sum()),
              "label change cents p50/p90/p99", torch.quantile(distance, torch.tensor([.5, .9, .99])).tolist(),
              "over 100c", int((distance > 100).sum()), flush=True)


def padded(rows):
    return tuple(torch.nn.utils.rnn.pad_sequence(t, batch_first=True).cuda()
                 for t in zip(*[(r[2].float(), r[3], r[4]) for r in rows]))


def terms(x, base, target, residual, label):
    valid = base[..., 0] > 0
    voiced = base[..., 3:5]
    value = (base[..., 1:3]*voiced).sum(-1)/voiced.sum(-1).clamp_min(1)+residual
    support = valid & (voiced >= 2).any(-1)
    ordinary = support & (target[..., 2] >= 2)
    common = ordinary & (target[..., 3] >= 2)
    same = membership(x[..., WIDTH-5], valid)
    distance = torch.ones(same.shape[-2:], dtype=torch.bool, device=x.device).triu(1).tril(4)
    pairs = (same & distance) & common[:, :, None] & common[:, None, :]
    wanted = target[..., label]
    change = value[:, None, :]-value[:, :, None]
    difference = wanted[:, None, :]-wanted[:, :, None]
    keep = pairs & (difference.abs() >= 100/CENTS)

    def avg(a, mask):
        return (a*mask).sum()/mask.sum().clamp_min(1)

    # Common support isolates target values from the amount of supervision.
    point = avg(F.smooth_l1_loss(value, wanted, reduction="none", beta=.4), common)
    rank = avg(F.softplus(-change*difference.sign()/.35), keep)
    return point+.25*rank, torch.stack([
        CENTS*avg((value-target[..., 0]).abs(), ordinary),
        CENTS*avg((value-wanted).abs(), common),
        avg((change*difference > 0).float(), keep),
    ])


def fit(args):
    cache = torch.load(args.cache, weights_only=True, map_location="cpu")
    if cache["parent"] != sha256(args.model.read_bytes()).hexdigest():
        raise ValueError("Training cache belongs to a different parent")
    parent = torch.load(args.model, weights_only=True, map_location="cpu")
    x, base, target = padded([r for r in cache["rows"] if not r[0]])
    valid = padded([r for r in cache["rows"] if r[0]])
    args.output.mkdir()
    diag = {}
    for label, mode in enumerate(("ordinary", "checked")):
        states = []
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = WordAccent().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.00055, fused=True)
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for step in range(args.steps):
                ids = torch.randint(len(x), (64,), device=x.device)
                bx, bb, bt = x[ids], base[ids], target[ids]
                opt.zero_grad(set_to_none=True)
                loss, _ = terms(bx, bb, bt, model(bx, bb[..., 0] > 0), label)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            model.eval()
            states.append({k: v.cpu() for k, v in model.state_dict().items()})
            print(mode, seed, round(time.monotonic()-start, 2),
                  torch.cuda.max_memory_allocated()//2**20, flush=True)
        with torch.inference_mode():
            prediction = []
            for state in states:
                model.load_state_dict(state)
                prediction.append(model(valid[0], valid[1][..., 0] > 0))
            residual = torch.stack(prediction).mean(0)
            diag[mode] = {key: {reference: terms(*valid, delta, column)[1].tolist()
                                for column, reference in enumerate(("ordinary", "checked"))}
                          for key, delta in (("before", torch.zeros_like(residual)), ("after", residual))}
        config = dict(states=states, label=mode, seeds=args.seeds, steps=args.steps)
        torch.save(dict(parent, word_accents=config), args.output/(mode+".pt"))
    print(json.dumps(diag, indent=2), flush=True)
    (args.output/"validation.json").write_text(json.dumps(diag, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    cache = sub.add_parser("freeze")
    cache.add_argument("inventory", type=Path)
    cache.add_argument("output", type=Path)
    cache.add_argument("--model", type=Path, default=WORK/"neural/neural.pt")
    cache.add_argument("--stride", type=int, default=3)
    targets = sub.add_parser("labels")
    targets.add_argument("cache", type=Path)
    targets.add_argument("output", type=Path)
    train = sub.add_parser("fit")
    train.add_argument("cache", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--model", type=Path, default=WORK/"neural/neural.pt")
    train.add_argument("--steps", type=int, default=400)
    train.add_argument("--seeds", type=int, nargs="+", default=[601, 602])
    args = cli.parse_args()
    if (args.action == "freeze" and args.stride < 1) or (args.action == "fit" and args.steps < 1):
        cli.error("Stride and steps must be positive")
    torch.set_num_threads(1)
    if args.action == "freeze":
        prepare(args)
    elif args.action == "labels":
        join(args.cache, args.output)
    else:
        fit(args)
