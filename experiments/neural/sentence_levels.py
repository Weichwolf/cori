# SPDX-License-Identifier: GPL-3.0-only
"""Learn bounded level adjustments on streamed Cori readings."""

import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.reset_data import inventory
from experiments.neural.reset_targets import original
from inference.cli import WORK, read_lexicon, stream_audio
from inference.frontend.text import WORD, chunks
from inference.models.reading_dialogue import quoted
from inference.models.vocoder import RATE, STEP
from inference.playback.reading_stream import TERMINAL, sentences

LIMIT = 2.
SEEDS = (1061, 1062)


def level(audio, rate):
    """Active RMS dB in 20 ms windows within 30 dB of the peak window."""
    size = rate//50
    x = np.pad(audio, (0, -len(audio)%size)).astype(np.float64).reshape(-1, size)
    power = np.mean(x*x, axis=1)
    return 10*np.log10(max(1e-12, power[power >= power.max()/1000].mean()))


def words(text):
    return WORD.findall(chunks(text))


def windows(text, state):
    return list(sentences(io.BytesIO(text.encode()), tag_gaps=state.get("tag_gaps", False),
                          paragraphs="paragraphs" in state, layout=state.get("paragraphs", {}).get("layout", False),
                          inverted="inverted" in state.get("relative", {})))


def render(text, lexicon, state):
    sizes = []

    def trace(x, gain):
        sizes.append(x.shape[1]*STEP)

    audio = np.frombuffer(b"".join(stream_audio(io.BytesIO(text.encode()), lexicon, state, trace=trace)),
                          dtype="<i2")
    if len(sizes) == 0 or sum(sizes) != len(audio):
        raise ValueError("Sentence traces do not cover the rendered waveform")
    return np.split(audio, np.cumsum(sizes)[:-1])


def features(pieces, levels):
    quote_state = False
    rows, kinds = [], []
    for index, (piece, db) in enumerate(zip(pieces, levels, strict=True)):
        flags, quote_state = quoted(piece, quote_state)
        mode = float(np.mean(flags)) if len(flags) else 0.
        count = len(words(piece))
        paragraph = piece.startswith("\n")
        end = piece.rstrip().rstrip("\"'’”)]")[-1:]
        if index:
            rows.append(((db-previous_db)/6., (db+24.)/8., (previous_db+24.)/8.,
                         np.log1p(count)/3., np.log1p(previous_count)/3., mode, previous_mode,
                         abs(mode-previous_mode), previous_end == "?", previous_end == "!",
                         end == "?", end == "!"))
            kinds.append(0 if paragraph else (1 if TERMINAL.search(previous) else 2))
        previous, previous_db, previous_count, previous_mode, previous_end = piece, db, count, mode, end
    return rows, kinds


def observed(pieces, audio):
    levels = [float(level(x.astype(np.float64)/32000, RATE)) for x in audio]
    x, kinds = features(pieces, levels)
    return levels, x, kinds


def rank(key):
    return sha256(f"sentence-level-v1:{key}".encode()).digest()


def sample(state):
    groups = defaultdict(lambda: defaultdict(list))
    for key, (name, part, text, _) in inventory().items():
        pieces = windows(text, state)
        token_lists = [words(piece) for piece in pieces]
        if not (2 <= len(pieces) <= 8 and 4 <= min(map(len, token_lists))
                and sum(map(len, token_lists)) <= 115
                and [w for unit in token_lists for w in unit] == [w for row in part for w in row[4]]):
            continue
        track = int(name.split("-")[0])
        groups[track//100][track].append((key, name, part, text, pieces, list(map(len, token_lists))))
    for chapters in groups.values():
        inner = set(sorted(chapters, key=rank)[:2])
        for held, count in ((False, 144), (True, 36)):
            candidates = [row for track, rows in chapters.items() if (track in inner) == held for row in rows]
            yield from ((held, row) for row in sorted(candidates, key=lambda row: rank(row[0]))[:count])


def read_levels(name, part, counts):
    labels, active, audio, rate, hop = original(name, part)
    levels = []
    start = 0
    for count in counts:
        end = start+count
        indices = np.flatnonzero(active & (labels >= start) & (labels < end))
        if not len(indices) or labels[indices[0]] != start or labels[indices[-1]] != end-1:
            return None
        a, b = np.rint(np.array([indices[0], indices[-1]+1])*hop*rate).astype(int)
        levels.append(float(level(audio[a:b], rate)))
        start = end
    return levels


def prepare(args):
    args.output.mkdir(parents=True)
    raw = args.parent.read_bytes()
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    rows = []
    now = time.monotonic()
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for held, (key, name, part, text, pieces, counts) in sample(state):
            target = read_levels(name, part, counts)
            if target is None:
                continue
            audio = render(text, lexicon, state)
            base, x, kinds = observed(pieces, audio)
            if 1 not in kinds:
                continue
            rows.append(dict(id=key, track=int(name.split("-")[0]), held=held,
                             base=base, x=x, kinds=kinds, target=target))
            if len(rows)%50 == 0:
                print(len(rows), round(time.monotonic()-now, 1), flush=True)
    fitting = {row["track"] for row in rows if not row["held"]}
    held = {row["track"] for row in rows if row["held"]}
    if not fitting or not held or fitting & held:
        raise ValueError("Expected disjoint inventory chapters")
    result = dict(parent=sha256(raw).hexdigest(), rows=rows, seconds=time.monotonic()-now)
    (args.output/"inventory.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    print(len(rows), len(fitting), len(held), round(result["seconds"], 2), flush=True)


def network(width, size):
    if width == 0:
        return nn.Linear(2, 1, bias=False)
    return nn.Sequential(nn.Linear(size+1, width), nn.SiLU(), nn.Linear(width, 1))


def policy(net, x, kinds, *, threshold=2.):
    """Keep gain tied to the sentence level and carry it over internal clauses."""
    previous = torch.zeros_like(x[:, 0, 0])
    output = [previous]
    for index in range(x.shape[1]):
        cues = x[:, index, :]
        kind = kinds[:, index]
        if net is None:
            step = 6*cues[:, 0]-previous
            correction = (step.clamp(-threshold, threshold)-step).clamp(-LIMIT, LIMIT)
        else:
            inputs = cues if len(list(net.children())) else cues[:, :1]
            correction = LIMIT*net(torch.cat((inputs, previous[:, None]/LIMIT), 1))[:, 0].tanh()
        previous = torch.where(kind == 1, correction, torch.where(kind == 2, previous, 0.))
        output.append(previous)
    return torch.stack(output, 1)


def pack(rows, device):
    return [pad_sequence([torch.tensor(row[field]) for row in rows], batch_first=True).to(device)
            for field in ("x", "kinds", "base", "target")]


def fit(args):
    raw = json.loads(args.inventory.read_bytes())
    folds = [[row for row in raw["rows"] if row["held"] == value] for value in (False, True)]
    device = "cuda"
    x, kinds, base, target = pack(folds[0], device)
    vx, vk, vb, vt = pack(folds[1], device)
    support = kinds == 1
    validation = vk == 1
    expected = target.diff(dim=1)
    reference = vt.diff(dim=1)[validation]
    initial = vb.diff(dim=1)[validation]
    controls = dict(raw=float((initial-reference).abs().mean()))
    for threshold in (1., 2., 3.):
        gains = policy(None, vx, vk, threshold=threshold)
        controls[f"cap-{threshold:g}"] = float((initial+gains.diff(dim=1)[validation]-reference).abs().mean())
    print("controls", controls, flush=True)
    report = {}
    args.output.mkdir(parents=True)
    for width in (0, 24):
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = network(width, x.shape[-1]).to(device)
            last = net if width == 0 else net[-1]
            nn.init.zeros_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)
            opt = torch.optim.AdamW(net.parameters(), lr=.005)
            key = f"w{width}-{seed}"
            best, curve = float("inf"), {}
            for update in range(1, 301):
                rows = torch.randint(len(x), (96,), device=device)
                mask = support[rows]
                opt.zero_grad(set_to_none=True)
                gain = policy(net, x[rows], kinds[rows])
                delta = (base[rows]+gain).diff(dim=1)[mask]-expected[rows][mask]
                loss = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=1.)+.12*gain.square().mean()
                loss.backward()
                opt.step()
                if update in (20, 60, 120, 200, 300):
                    with torch.no_grad():
                        predicted = (vb+policy(net, vx, vk)).diff(dim=1)[validation]
                        curve[update] = float((predicted-reference).abs().mean())
                    if curve[update] < best:
                        best = curve[update]
                        torch.save(dict(width=width, size=x.shape[-1], parent=raw["parent"],
                                        net=net.state_dict()), args.output/f"{key}.pt")
            report[key] = curve
            print(key, curve, flush=True)
    (args.output/"fit.json").write_text(json.dumps(dict(controls=controls, curves=report,
        fitting=len(x), inner=len(vx), seams=[int(support.sum()), int(validation.sum())]), indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("parent", type=Path)
    train = sub.add_parser("fit")
    train.add_argument("inventory", type=Path)
    for cmd in (prep, train):
        cmd.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    (prepare if args.command == "prepare" else fit)(args)
