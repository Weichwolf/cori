#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train matched direct and audio-response pitch heads on fixed inventory readings."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.response_mel import context, original, network as probe
from experiments.neural.response_data import WORK, sample, inner
from experiments.neural.predicted_clock import voiced_targets
from inference.models.reading_response import CENTS, features, network

SEEDS = (573, 574, 575, 576)
STEPS = (0, 5, 15, 40, 100, 200)


def response(hz):
    """Local derivative of audio pitch with respect to input pitch."""
    return (6*np.log2(hz[2].clip(min=1)/hz[0].clip(min=1))).clip(0, 1.5)


@torch.no_grad()
def collect(root):
    probes = []
    for weights in torch.load(root/"mel.pt", weights_only=True):
        model = probe().cuda()
        model.load_state_dict(weights)
        probes.append(model.eval())
    rows, diagnostic, half = [], [], []
    for key, (name, part, _, _) in sample(True).items():
        with np.load(root/"probes"/(key+".npz")) as data:
            words, speech, pitch, prob, hz = (data[k] for k in ("words", "speech", "pitch", "voice", "hz"))
            mel = torch.from_numpy(data["mel"]).cuda()
        ref, active, f0 = original(name, part)
        voiced = speech & (prob > .5)
        target = voiced_targets(words, voiced, ref, f0*active)
        mask = (target > 0) & (hz[:3] > 0).all(0)
        real = 1200*np.log2(target.clip(min=1)/194)
        audio = 1200*np.log2(hz.clip(min=1)/194)
        p = torch.from_numpy(pitch[1]/CENTS)[None]
        x = features(p, torch.from_numpy(prob)[None], torch.ones_like(p, dtype=torch.bool))[0].numpy()
        rows.append((inner(name), np.column_stack([x, pitch[1], audio[1], response(hz), real])[mask]))
        if inner(name):
            if not np.allclose(pitch[2]-pitch[0], 200, atol=.001):
                raise ValueError("Pitch intervention not applied")
            spectra = context(mel)
            est = torch.stack([m(spectra) for m in probes]).mean(0).squeeze(-1).cpu().numpy()*300
            valid = mask & (hz[3] > 0)
            shift = (audio[3]-audio[1])[valid]
            half.append(np.column_stack([shift, 50*response(hz)[valid]]))
            diagnostic.append([real[mask].std(), pitch[1, mask].std(), est[1, mask].std(),
                               audio[1, mask].std(), np.median((est[2]-est[0])[mask])/2,
                               np.median((audio[2]-audio[0])[mask])/2,
                               np.median(abs(est[1, mask]-audio[1, mask])),
                               np.median(abs(pitch[1, mask]-audio[1, mask]))])
    print("mean of passage diagnostics", np.mean(diagnostic, 0).round(2))
    change, pred = np.concatenate(half).T
    print("half step", len(pred), "median actual, estimated", np.median(change), np.median(pred),
          "median abs error fixed, local", np.median(abs(change-50)), np.median(abs(change-pred)),
          "mean abs error fixed, local", np.mean(abs(change-50)), np.mean(abs(change-pred)))
    return rows


def pack(rows, held):
    values = [torch.tensor(v, dtype=torch.float32) for h, v in rows if h == held]
    if not all(len(v) for v in values):
        raise ValueError("No common voiced frames")
    length = torch.tensor([len(v) for v in values], device="cuda")
    ids = torch.arange(len(length), device="cuda").repeat_interleave(length)
    print("inner" if held else "fit", len(values), len(ids))
    return torch.cat(values).cuda(), ids, length


def metrics(model, data, rendered):
    rows, ids, lengths = data
    direct, audio, slope, target = rows[:, 6:].unbind(1)
    shift = model(rows[:, :6]).flatten()*100
    pitch = audio+slope*shift if rendered else direct+shift

    def spread(value):
        def mean(x):
            return torch.zeros_like(lengths, dtype=x.dtype).scatter_add_(0, ids, x)/lengths
        return (mean((value-mean(value)[ids]).square())+1).sqrt()

    distance = (spread(pitch)-spread(target)).abs().mean()
    point = F.smooth_l1_loss(pitch, target, beta=60)
    stats = torch.stack([(pitch-target).abs().mean(), distance, shift.abs().mean()])
    return (point+.8*distance)/100, stats


def fit(train, valid, width, rendered, seed):
    torch.manual_seed(seed)
    model = network(width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.014, fused=True)
    history, states = [], []
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            with torch.no_grad():
                history.append(metrics(model, valid, True)[1])
                states.append({k:v.cpu() for k, v in model.state_dict().items()})
        if step == STEPS[-1]:
            break
        loss, _ = metrics(model, train, rendered)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return torch.stack(history), states


def run(root):
    rows = collect(root)
    train, valid = pack(rows, False), pack(rows, True)
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    for width in (0, 16):
        for rendered in (False, True):
            name = ("audio" if rendered else "direct")+str(width)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            trials = [fit(train, valid, width, rendered, seed) for seed in SEEDS]
            stats = torch.stack([t[0] for t in trials]).cpu()
            loss = stats[:, :, 0]+.8*stats[:, :, 1]
            idx = int(loss.mean(0).argmin())
            print(name, "seconds", round(time.perf_counter()-start, 2),
                  "MiB", round(torch.cuda.max_memory_allocated()/2**20, 1),
                  "curve", loss.mean(0).numpy().round(2), "best", STEPS[idx],
                  "metrics", stats[:, idx].mean(0).numpy().round(2),
                  "deltas", (loss[:, idx]-loss[:, 0]).numpy().round(2), flush=True)
            if idx:
                config = dict(width=width, states=[t[1][idx] for t in trials])
                (root/name).mkdir()
                torch.save(dict(parent, response=config), root/name/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
