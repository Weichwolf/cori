# SPDX-License-Identifier: GPL-3.0-only
"""Train text-derived prosody and spectrum jointly with a fixed Vocos decoder."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.willows_trials import features
from inference.cli import WORK, load_network
from inference.models.vocoder import RATE, STEP
from training.corpus.splits import VALID

PARENT = WORK/"neural/vocos-anchor.pt"


def digest():
    with PARENT.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache(path):
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)
    books = WORK/"catalog-92/sources"
    sources = [(WORK/"dash-joins", VALID, None)]
    for edition in ("secret-agent", "seacole", "moving-pictures"):
        name = "secret-agent-v2" if edition == "secret-agent" else edition
        sources.append((books/name/"inventory", None, edition))
    rows, targets, train, dev = [], [], [], []
    offset = 0
    for folder, validation, edition in sources:
        x, mel, fitting, held = features(folder, parent, validation, edition)
        for group, dest in ((fitting, train), (held, dev)):
            if group is not None:
                dest.extend((offset+start, n) for bucket in group.groups.values()
                            for start, n in bucket.tolist())
        rows.append(x.cpu())
        targets.append(mel.cpu())
        offset += len(x)
    for group in train, dev:
        print(len(group), "units", sum(n for _, n in group)*STEP/RATE/3600, "hours",
              max(n for _, n in group), "max frames")
    torch.save(dict(parent=digest(), rows=torch.cat(rows), targets=torch.cat(targets),
                    train=train, dev=dev), path)


def batches(units, budget, seed):
    """Visit each unit once. Randomize neighbours within similar lengths."""
    rng = np.random.default_rng(seed)
    ranked = sorted(units, key=lambda item: item[1]*rng.uniform(.92, 1.08))
    packed, batch, longest = [], [], 0
    for item in ranked:
        if batch and max(longest, item[1])*(len(batch)+1) > budget:
            packed.append(batch)
            batch, longest = [], 0
        batch.append(item)
        longest = max(longest, item[1])
    if batch:
        packed.append(batch)
    rng.shuffle(packed)
    return packed


def contour_terms(pitch, tone, mask):
    """Match voiced intervals without bridging unvoiced phone boundaries."""
    error = pitch-tone
    intervals = []
    missing = (~mask).long().cumsum(1)
    for lag in (1, 4, 12):
        pairs = mask[:, :-lag] & (missing[:, lag:] == missing[:, :-lag])
        gap = (error[:, lag:]-error[:, :-lag]).abs()
        intervals.append(((gap*pairs).sum(1)/pairs.sum(1).clamp_min(1)).mean())

    def spread(value):
        count = mask.sum(1).clamp_min(1)
        mean = (value*mask).sum(1)/count
        return (((value-mean[:, None]).square()*mask).sum(1)/count+1e-5).sqrt()

    return torch.stack(intervals).mean(), (spread(pitch)-spread(tone)).abs().mean()


def regularize(model):
    # Hide the same channels throughout a unit so temporal differences stay coherent.
    def drop_channels(module, inputs, value):
        return F.dropout1d(value.transpose(1, 2), .25, module.training).transpose(1, 2)

    model.text.register_forward_hook(drop_channels)
    model.spectrum.register_forward_hook(drop_channels)
    for block in [*model.front, *model.back]:
        block.mix[-1].p = .25


def score(net, rows, targets, batch, contour=False):
    start, length = torch.tensor(batch, device=rows.device).unbind(1)
    clock = torch.arange(max(n for _, n in batch), device=rows.device)
    valid = clock < length[:, None]
    ids = (start[:, None]+clock).masked_fill(~valid, 0)
    source = rows[ids].float()*valid[..., None]
    target = targets[ids].float()
    hz = source[..., -1]
    voiced = (hz > 0).float()
    tone = (hz.clamp_min(1)/194).log()*5*voiced
    power = (target.logsumexp(-1)-1)/2
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel, _, pitch, voice, energy = net(source[..., :-1], valid)
    active = valid & (target.amax(-1) > -4.5)
    pair = active[:, 1:] & active[:, :-1]

    def mean(error, support):
        return ((error*support).sum(1)/support.sum(1).clamp_min(1)).mean()

    def motion(values):
        return (values.diff(dim=1).abs()*pair[..., None]).sum(1)/pair.sum(1, keepdim=True).clamp_min(1)

    delta = mel-target
    magnitude = mean(delta.abs().mean(-1), valid)
    change = mean(delta.diff(dim=1).abs().mean(-1), pair)
    movement = (motion(mel)-motion(target)).abs().mean()
    texture = mean((mel.diff(n=2).abs().mean(-1)-target.diff(n=2).abs().mean(-1)).abs(), active)
    extra = contour_terms(pitch, tone, valid & voiced.bool()) if contour else ()
    return torch.stack((magnitude, change, movement, texture, mean((pitch-tone).abs(), valid*voiced),
                        mean(F.binary_cross_entropy_with_logits(voice, voiced, reduction="none"), valid),
                        mean((energy-power).abs(), valid), *extra))


def save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def fit(args):
    from inference.models.reading_joint import JointAcoustics
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    data = torch.load(args.root/"data.pt", map_location="cpu", weights_only=True, mmap=True)
    if data["parent"] != digest():
        raise ValueError("Anchor checkpoint changed")
    rows, targets = data["rows"].cuda(), data["targets"].cuda()
    state = torch.load(PARENT, weights_only=True, map_location="cpu")
    net = load_network(state).cuda().eval().requires_grad_(False)
    # Aligned inventory frames omit the extra text-only prominence channel.
    del net.prominence
    model = JointAcoustics(state["width"], args.width).cuda()
    net.joint_acoustics = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    weights = rows.new_tensor([1., .2, .32, .12, .32, .14, .18], dtype=torch.float32)
    if args.contour:
        regularize(model)
        weights = weights.new_tensor([1., .2, .08, .04, .32, .14, .18, .45, .16])
    held = batches(data["dev"], args.frames, 17)
    out = args.root/args.name
    out.mkdir(exist_ok=args.resume)
    latest = out/"resume.pt"
    first, best, step = 0, math.inf, 0
    config = dict(parent=data["parent"], seed=args.seed, width=args.width, epochs=args.epochs,
                  frames=args.frames, lr=args.lr)
    if args.contour:
        config.update(contour=True)
    if args.resume:
        last = torch.load(latest, map_location="cpu", weights_only=True)
        if last["config"] != config:
            raise ValueError("Resume configuration changed")
        model.load_state_dict(last["weights"])
        optimizer.load_state_dict(last["optimizer"])
        torch.cuda.set_rng_state(last["rng"])
        first, best, step = last["epoch"]+1, last["best"], last["step"]
    print(config, sum(p.numel() for p in model.parameters()), "learnable parameters", flush=True)
    print("columns mel change motion texture pitch voicing energy", "interval spread" if args.contour else "", flush=True)
    stop = args.epochs if args.stop_after is None else args.stop_after
    if not first <= stop <= args.epochs:
        raise ValueError("Invalid stopping epoch")
    for epoch in range(first, stop+1):
        began = time.monotonic()
        train = batches(data["train"], args.frames, args.seed+epoch) if epoch else []
        model.train()
        total = torch.zeros_like(weights)
        for index, batch in enumerate(train):
            progress = (epoch-1+index/len(train))/args.epochs
            step += 1
            lr = args.lr*min(step/500, 1.)*(.55+.45*math.cos(math.pi*progress))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            terms = score(net, rows, targets, batch, args.contour)
            (terms@weights).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += terms.detach()*len(batch)
            if (index+1)%250 == 0:
                print("progress", epoch, index+1, len(train), round(time.monotonic()-began, 1), flush=True)
        model.eval()
        with torch.no_grad():
            values = sum(score(net, rows, targets, b, args.contour)*len(b) for b in held)/len(data["dev"])
        val = float(values@weights)
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation score")
        print("epoch", epoch, "step", step, "seconds", round(time.monotonic()-began, 2),
              "train", (total/len(data["train"])).cpu().numpy().round(5),
              "dev", values.cpu().numpy().round(5), "loss", round(val, 6),
              "peakMiB", torch.cuda.max_memory_allocated()//2**20, flush=True)
        checkpoint = dict(width=args.width, weights=model.state_dict(), epoch=epoch, validation=values)
        if val < best:
            save(dict(state, joint_acoustics=checkpoint), out/"best.pt")
            best = val
        if epoch in (1, 3, 5, 10, 20, 40, 60, 80, stop):
            save(dict(state, joint_acoustics=checkpoint), out/f"epoch-{epoch}.pt")
        save(dict(config=config, epoch=epoch, step=step, best=best, weights=model.state_dict(),
                  optimizer=optimizer.state_dict(), rng=torch.cuda.get_rng_state()), latest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--name", default="joint384")
    cli.add_argument("--epochs", type=int, default=80)
    cli.add_argument("--stop-after", type=int, help="Stop early without shortening the learning rate schedule")
    cli.add_argument("--frames", type=int, default=6144)
    cli.add_argument("--width", type=int, default=384)
    cli.add_argument("--lr", type=float, default=.00018)
    cli.add_argument("--seed", type=int, default=1701)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--contour", action="store_true")
    args = cli.parse_args()
    if args.prepare:
        args.root.mkdir(exist_ok=True, parents=True)
        cache(args.root/"data.pt")
    else:
        fit(args)
