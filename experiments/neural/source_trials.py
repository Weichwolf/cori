#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare shared and separate neural gains for coherent and residual energy."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.source_cache import check, VALID
from training.corpus.clause_batches import Batches
from inference.models.reading_source import Balance


def dataset(rows, device):
    groups = [defaultdict(list), defaultdict(list)]
    fields = []
    start = 0
    for name, held, phones, mel, pitch, real, _, pred, _ in rows:
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Training only")
        n = len(mel)
        groups[held][((n+31)//32)*32].append((start,n))
        start += n
        active = (phones != 1) & (torch.arange(n) >= 3) & (torch.arange(n) < n-3)
        def normalize(power):
            total = power.sum((-1,-2))
            level = total[active].mean().clamp_min(1e-10)
            return power/level
        if not active.any():
            raise ValueError("Empty training clause")
        fields.append((mel, pitch, active, normalize(real), normalize(pred)))
    return tuple(torch.cat(x).to(device) for x in zip(*fields)), [Batches(g, device) for g in groups]


def errors(real, pred, gain, valid):
    def log(x):
        return 10*torch.log10(x+1e-5)
    shifted = pred*torch.pow(10., gain/10)
    def mean(v):
        return (v*valid).sum()/valid.sum().clamp_min(1)
    bands = (log(real.sum(-1))-log(shifted.sum(-1))).abs().mean(-1)
    separate = (log(real)-log(shifted)).abs().mean((-1,-2))
    def ratio(x):
        return x[...,0].sum(-1)/(x.sum((-1,-2))+1e-5)
    share = (ratio(real)-ratio(shifted)).abs()
    def profile(x):
        return log((x*valid[...,None,None]).sum(1)/valid.sum(1)[:,None,None].clamp_min(1))
    profile_error = (profile(real)-profile(shifted)).abs().mean()
    return torch.stack([mean(bands), mean(separate), mean(share), profile_error, mean(gain.square().mean((-1,-2)))])


def scores(net, data, ids):
    x, pitch, active, real, pred = data
    gain = net(x[ids].float(), pitch[ids].float())
    return errors(real[ids], pred[ids], gain, (ids >= 0) & active[ids])


def fit(data, train, samples, width, separate, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Balance(width, separate).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    start = time.monotonic()
    for step in range(steps+1):
        if step in (0, 50, 150, steps):
            with torch.no_grad():
                stats = torch.stack([scores(model,data,ids) for ids in samples]).mean(0)
                print(width, separate, seed, step, stats.cpu().numpy().round(4), flush=True)
        if step == steps:
            break
        band, split, share, profile, reg = scores(model,data,train.sample(8192,rng))
        loss = band+split+5*share+.5*profile+.07*reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    print("seconds, MiB",round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20))
    return model.cpu().state_dict()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=500)
    cli.add_argument("--seeds", type=int, nargs="+", default=[489,490,491])
    args = cli.parse_args()
    torch.set_num_threads(1)
    rows = torch.load(args.cache, weights_only=True, map_location="cpu")
    data, (train, held) = dataset(rows,"cuda")
    print("clauses", len(train.choices),len(held.choices))
    torch.manual_seed(489)
    rng = np.random.default_rng(489)
    samples = [held.sample(4096,rng) for _ in range(20)]
    args.output.mkdir()
    for mode,width,separate in [("shared",48,False),("split",48,True),("wide",128,True)]:
        states = [fit(data,train,samples,width,separate,seed,args.steps) for seed in args.seeds]
        torch.save(dict(width=width,separate=separate,states=states),args.output/(mode+".pt"))
