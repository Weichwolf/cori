# SPDX-License-Identifier: GPL-3.0-only
"""Training entry points for the net model."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.corpus.clause_batches import load
from training.corpus.splits import VALID
from inference.models.reading_net import Reading, WIDTH
from inference.frontend.clauses import STRESS_WIDTH


def movement(pitch, target, voiced):
    """Compare local melodic intervals within voiced regions at multiple scales."""
    error = pitch-target
    terms = []
    for lag in (4, 12, 32, 64):
        if lag >= error.size(1):
            continue
        pair = voiced[:, lag:]*voiced[:, :-lag]
        delta = error[:, lag:]-error[:, :-lag]
        terms.append((delta.abs()*pair).sum()/pair.sum().clamp_min(1))
    return sum(terms)/max(1, len(terms))


def loss(net, inputs, targets, ids, contour=False, intervals=False, *, spectral_target=None):
    valid = ids >= 0
    rows = inputs[ids].float().masked_fill(~valid[..., None], 0)
    target = targets[ids].float()
    f0 = rows[..., -1]
    voiced = (f0 > 0).float()
    tone = (f0.clamp_min(1)/194).log()*5*voiced
    power = (target.logsumexp(-1)-1)/2
    teacher = torch.stack((tone, voiced, power), -1) if net.training else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel, dur, pitch, voice, energy = net(rows[..., :-1], valid, teacher)
        if spectral_target is not None:
            parent, reference_mix = spectral_target
            with torch.no_grad():
                parent_mel = parent(rows[..., :-1], valid)[0]
                target = torch.lerp(parent_mel, target, reference_mix)
    def mean(cost, weight=valid):
        return (cost*weight).sum()/weight.sum().clamp_min(1)
    clock = rows[..., -3]
    # Every phone gets one vote for duration regardless of its alignment length.
    timing = mean(F.smooth_l1_loss(dur, clock, reduction="none"), (-clock).exp()*valid)
    pitch_loss = mean((pitch-tone).abs(), voiced*valid)
    if contour:
        # Match total predicted time and voiced pitch spread within each intact clause.
        ratio = ((dur-clock).clamp(-3, 2).exp()*valid).sum(1)/valid.sum(1)
        timing = timing+.25*(ratio-1).abs().mean()
        def spread(z):
            count = voiced.sum(1).clamp_min(1)
            centre = (z*voiced).sum(1)/count
            return ((((z-centre[:, None]).square()*voiced).sum(1)/count)+1e-4).sqrt()
        pitch_loss = pitch_loss+.45*(spread(pitch)-spread(tone)).abs().mean()
    if intervals:
        pitch_loss = pitch_loss+movement(pitch, tone, voiced)
    delta = mel-target
    detail = mean(delta.diff(dim=1).abs().mean(2), valid[:, 1:])
    return torch.stack([mean(delta.abs().mean(2)), detail, timing,
                        pitch_loss,
                        mean(F.binary_cross_entropy_with_logits(voice, voiced, reduction="none")),
                        mean((energy-power).abs())])


def train(data, output, steps, width, attention, seed, warm=None, pitch_bins=False, contour=False, stress=False, intervals=False, phrase=False):
    vocab, x, mel, train_set, val_set = data
    torch.manual_seed(seed)
    net = Reading(len(vocab)+1, width, attention, pitch_bins, stress, phrase).cuda()
    side_state = {}
    if warm:
        initial = torch.load(warm, weights_only=True, map_location="cuda")
        if initial["vocab"] != vocab or initial["attention"] != attention:
            raise ValueError("Vocabulary mismatch")
        if "pitch_sources" in initial:
            raise ValueError("Use tools/adapt_melody.py for external pitch sources")
        if stress and not initial.get("stress"):
            if "timing" in initial:
                raise ValueError("Rebuild the external timing predictor with matching stress inputs")
            # Preserve every old prediction at the start of the paired comparison.
            initial["net"]["encode.0.weight"] = F.pad(initial["net"]["encode.0.weight"], (0, STRESS_WIDTH))
        if phrase and not initial.get("phrase"):
            initial["net"].update({"phrase."+k:v for k,v in net.phrase.state_dict().items()})
        net.load_state_dict(initial["net"])
        fields = ("timing", "gaps", "gap_marks", "gap_seed", "pronunciations", "breaks",
                  "break_threshold", "break_seconds", "air", "air_seed", "air_step",
                  "inhale", "inhale_mix", "inhale_step", "inhale_seed")
        side_state = {k:initial[k] for k in fields if k in initial}
    opt = torch.optim.AdamW(net.parameters(), lr=.0003 if warm else .001, fused=True)
    weights = torch.tensor([1., .35, .6, .2, .15, .25], device="cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00008)
    torch.manual_seed(320)
    rng = np.random.default_rng(320)
    validation = [val_set.sample(4096, rng) for _ in range(12)]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats()
    print(output.stem, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
    best = float("inf")
    start = time.monotonic()
    for step in range(1, steps+1):
        opt.zero_grad(set_to_none=True)
        costs = loss(net, x, mel, train_set.sample(4096, rng), contour, intervals)
        (costs @ weights).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step in (1, 50, steps) or step%250 == 0:
            net.eval()
            with torch.no_grad():
                score = torch.stack([loss(net, x, mel, ids) for ids in validation]).mean(0)
            net.train()
            value = float(score @ weights)
            if not np.isfinite(value):
                raise ValueError("Invalid validation loss")
            if value < best:
                best = value
                temp = output.with_suffix(".tmp")
                torch.save(dict(kind="reading", net=net.state_dict(), vocab=vocab,
                                width=width, attention=attention, seed=seed, step=step, pitch_bins=pitch_bins,
                                validation=score.tolist(), intervals=intervals, contour=contour, clauses=True, stress=stress, phrase=phrase, **side_state), temp)
                temp.replace(output)
            print(output.stem, step, np.round(score.tolist(), 4), round(time.monotonic()-start, 2),
                  "s", round(torch.cuda.max_memory_allocated()/2**20), "MiB", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--width", type=int, default=192)
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--seed", type=int, default=320)
    cli.add_argument("--sentences", action="store_true")
    cli.add_argument("--phrase", action="store_true")
    cli.add_argument("--intervals", action="store_true")
    cli.add_argument("--contour", action="store_true")
    cli.add_argument("--stress", type=Path)
    cli.add_argument("--pitch-bins", action="store_true")
    cli.add_argument("--warm", type=Path)
    cli.add_argument("--arch", choices=["both", "attention", "local"], default="both")
    args = cli.parse_args()
    if args.steps <= 0 or args.width < 16 or args.width%4:
        cli.error("Provide positive steps and a width divisible by four")
    args.output.mkdir()
    torch.set_float32_matmul_precision("high")
    w = args.work
    import inference.frontend.lexical_stress as lexical_stress
    positions = lexical_stress.load(args.stress) if args.stress else None
    data = load(w/"control-all", w/"clause-units.json", "cuda", VALID, w/"mel22", positions, args.sentences)
    for arch in ("attention", "local"):
        if args.arch in (arch, "both"):
            train(data, args.output/(arch+".pt"), args.steps, args.width,
                  arch == "attention", args.seed, args.warm, args.pitch_bins, args.contour, bool(args.stress), args.intervals, args.phrase)
