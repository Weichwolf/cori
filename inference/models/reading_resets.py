# SPDX-License-Identifier: GPL-3.0-only
"""Joint changes in pause length, pitch and level at the next sentence onset."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_turns import MARKS, seams
from inference.models.vocoder import RATE, STEP

HOP = STEP/RATE
WINDOW = .30
SCALE = (300., 200., 3.)  # ms, cents, dB


def network(size, width):
    net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.2), nn.Linear(width, 3))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def sides(words, active, index, left, right, hop):
    """Up to 300 ms of speech at each edge, never crossing another clause."""
    count = round(WINDOW/hop)
    before = np.flatnonzero(active & (words >= left) & (words < index))
    after = np.flatnonzero(active & (words >= index) & (words < right))
    return before[-count:], after[:count]


def summary(prosody, ids):
    pitch, voice, energy = prosody[ids].T
    voiced = voice > 0
    return np.array([pitch[voiced].mean() if voiced.any() else 0.,
                     voiced.mean(), energy.mean()], dtype=np.float32)


def features(cues, gap, before, after):
    return [*cues, gap/1000, *before, *after, *(after-before)]


def locations(text, inside=False):
    sizes = [len(w) for w, _ in clauses(text, complete=True)]
    edges = np.cumsum([0]+sizes)
    for j, cues, _ in seams(text, inside):
        yield (*map(int, edges[j:j+3]), cues)


def clock(frames):
    first = frames[:, -1] < -1+2/(7*np.exp(frames[:, -2]))
    return np.cumsum(first & (frames[:, 7] == 1))-1


@torch.inference_mode()
def analyze(net, frames):
    x = torch.as_tensor(frames, device=next(net.parameters()).device)[None]
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    _, _, pitch, voice, energy = net(x, valid)
    return torch.stack([pitch, voice, energy], -1)[0].cpu().numpy()


@torch.inference_mode()
def predict(rows, config):
    x = torch.tensor(rows, dtype=torch.float32)[:, :config["size"]]
    model = network(config["size"], config["width"]).eval()
    outputs = []
    for state in config["states"]:
        model.load_state_dict(state)
        outputs.append(model(x).tanh())
    return torch.stack(outputs).mean(0).numpy()*np.asarray(config["scale"])


def resize(frames, gaps):
    """Replace complete silence phones, preserving the phone clock elsewhere."""
    chunks = []
    cursor = 0
    for start, end, length in gaps:
        if start < cursor or end <= start or length < 1:
            raise ValueError("Invalid sentence gap")
        chunks.append(frames[cursor:start])
        gap = np.repeat(frames[start:start+1], length, axis=0)
        gap[:, -2] = np.log(length/7)
        gap[:, -1] = (np.arange(length)+.5)*2/length-1
        chunks.append(gap)
        cursor = end
    return np.concatenate([*chunks, frames[cursor:]])


@torch.inference_mode()
def adjust(net, frames, silence, text, inside, config, history=None):
    """Use the uncorrected text prediction. Never revisit already emitted audio."""
    words = clock(frames)
    speech = frames[:, 2] != silence
    # Text and Clock discard the final nine features. Skip their acoustic pass.
    prosody = analyze(net, frames) if config["size"] > 21 else None

    def describe(ids):
        return summary(prosody, ids) if prosody is not None else np.zeros(3, np.float32)

    rows, regions = [], []
    parts = list(clauses(text, complete=True))
    if history is not None:
        if history and history["terminal"]:
            joined = history["text"]+" "+text
            row = next(r for r in seams(joined, history["inside"]) if r[0] == history["index"])
            _, after = sides(words, speech, 0, 0, len(parts[0][0]), HOP)
            gap = (history["tail"]+after[0])*HOP*1000
            rows.append(features(row[1], gap, history["end"], describe(after)))
            regions.append((0, int(after[0]), 0, len(parts[0][0]), True))
        last = int(words[-1])+1
        before, _ = sides(words, speech, last, last-len(parts[-1][0]), last, HOP)
        history.update(text=text, inside=inside, index=len(parts)-1, end=describe(before),
                       tail=len(words)-1-int(before[-1]), terminal=parts[-1][1] in MARKS)
    for left, index, right, cues in locations(text, inside):
        before, after = sides(words, speech, index, left, right, HOP)
        start, end = int(before[-1])+1, int(after[0])
        rows.append(features(cues, (end-start)*HOP*1000, describe(before), describe(after)))
        regions.append((start, end, index, right, False))
    level = np.zeros(len(frames), dtype=np.float32)
    gaps = []
    if rows:
        for (start, end, index, right, released), (ms, cents, db) in zip(
                regions, predict(rows, config), strict=True):
            if end > start:
                minimum = end-start if released else round(.10/HOP)
                length = max(minimum, end-start+round(ms/(1000*HOP)))
                if length != end-start:
                    gaps.append((start, end, length))
            ids = np.flatnonzero(speech & (words >= index) & (words < right))
            fade = np.clip((.60-(np.arange(len(ids))+.5)*HOP)/.30, 0., 1.)
            frames[ids, -3] += fade*cents*(5*np.log(2)/1200)
            level[ids] = fade*db
    # Keep the prominence and clock columns in their original positions.
    output = np.insert(frames, frames.shape[1]-3, level, axis=1)
    return resize(output, gaps)
