# SPDX-License-Identifier: GPL-3.0-only
"""Estimate quiet and breathier pause spectra from timing and clause context."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn

from clause_batches import load
from control_clause import WIDTH
from control_net import VALID


class Inhale(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH+7, 96), nn.SiLU(), nn.Linear(96, 96),
                                 nn.SiLU(), nn.Linear(96, 160))

    def forward(self, x):
        clock = x[..., -2:]
        duration = clock[..., :1].exp()*7
        position = (clock[..., 1:]+1)*.5
        elapsed, left = position*duration, (1-position)*duration
        h = torch.cat((x[..., 10:10+WIDTH], clock, elapsed/50, left/50,
                       (-elapsed/10).exp(), (-left/10).exp(), (-elapsed/30).exp()), -1)
        base, extra = self.net(h).chunk(2, dim=-1)
        median = base-9
        return median, median+nn.functional.softplus(extra)


def condition(model, x, mel, mix):
    median, upper = model(x)
    if mix == "long":
        # Preserve the original short gaps. Gradually introduce the stronger
        # early breath as the pause grows from about 0.58 s to 0.93 s.
        duration = 7*x[..., -2:-1].exp()
        strength = ((duration-50)/30).clamp(0, 1)
        shaped = median+.6*(upper-median)
        source = mel+strength*(shaped-mel)
    else:
        source = median+mix*(upper-median)
    return torch.where((x[..., 2] == 1).unsqueeze(-1), source, mel)


def select(x, mel, batches):
    ids = []
    for width, group in batches.groups.items():
        offsets = torch.arange(width, device=x.device)
        start, size = group.unbind(1)
        ids.append((start[:, None]+offsets)[offsets < size[:, None]])
    ids = torch.cat(ids)
    duration = x[ids, -3].float().exp()*7
    distance = .5*duration*(1-x[ids, -2].float().abs())
    ids = ids[(x[ids, 2] == 1) & (duration > 29.5) & (distance > 6) & (x[ids, -1] == 0)]
    # Average local log spectra so the upper quantile describes energy changes
    # across breaths, with less bias from individual random noise peaks.
    smooth = mel[ids[:, None]+torch.arange(-3, 4, device=x.device)].float().mean(1)
    return x[ids, :-1].float(), smooth


def errors(model, inputs, target):
    median, upper = model(inputs)
    diff = target-upper
    return torch.stack([(target-median).abs().mean(),
                        torch.maximum(.8*diff, -.2*diff).mean(),
                        (target < upper).float().mean()])


def train(work, checkpoint, seeds, steps):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "air" not in state or state.get("stress"):
        raise ValueError("Expected the standard Air checkpoint")
    vocab, x, mel, train_set, val_set = load(work/"control-all", work/"clause-units.json",
                                            "cuda", VALID, work/"mel22")
    if vocab != state["vocab"]:
        raise ValueError("Vocabulary mismatch")
    inputs, target = select(x, mel, train_set)
    validation = select(x, mel, val_set)
    print("frames", len(inputs), len(validation[0]), flush=True)
    del x, mel
    for seed in seeds:
        torch.manual_seed(seed)
        model = Inhale().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
        best = float("inf")
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, steps+1):
            ids = torch.randint(len(inputs), (2048,), device="cuda")
            opt.zero_grad(set_to_none=True)
            loss = errors(model, inputs[ids], target[ids])
            (loss[0]+2*loss[1]).backward()
            opt.step()
            schedule.step()
            if step in (1, 50, steps) or step%250 == 0:
                with torch.no_grad():
                    score = errors(model, *validation)
                print(seed, step, score.cpu().numpy().round(4), round(time.monotonic()-start, 2),
                      round(torch.cuda.max_memory_allocated()/2**20), flush=True)
                value = float(score[0]+2*score[1])
                if value < best:
                    best = value
                    for tag, mix in (("median", 0.), ("upper", 1.), ("long", "long")):
                        output = work/f"{tag}{seed}"
                        if step == 1:
                            output.mkdir()
                        state.update(inhale=model.state_dict(), inhale_step=step,
                                     inhale_mix=mix, inhale_seed=seed)
                        torch.save(state, output/"attention.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[322, 323])
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("Provide a positive step count")
    train(args.work, args.checkpoint, args.seeds, args.steps)
