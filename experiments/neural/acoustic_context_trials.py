# SPDX-License-Identifier: GPL-3.0-only
"""Compare coarse-time and phone context during full acoustic decoder continuation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.neural.mel_scales_waveform import Waveform, batch
from experiments.neural.spectral_clock import average, digest
from experiments.neural.willows_trials import features, reference_mix
from inference.cli import WORK, load_network
from inference.models.reading_context_decoder import AcousticContext
from training.corpus.splits import VALID
from training.fit.reading_net import loss

ARMS = ("local", "uniform", "phone")
SEEDS = (891, 892)
WIDTH = 128


def free_cost(reader, renderer, pack):
    _, _, specs, keep, _, _, _, controls, _, _, valid, _ = pack
    mel = reader(controls, valid)[0]
    frame = average((mel-specs[:, :, 0].float()).abs().mean(-1), keep)
    return torch.cat((frame[None], renderer.losses(mel, pack)))


def free_cache(path, parent):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not state.get("decoder_input") or state["parent"] != digest(parent):
        raise ValueError("Expected the frozen text clock for this parent")
    groups = [[], []]
    for row in state["clocks"][0]:
        groups[row[1]].append(tuple(value.cuda() for value in row[2:]))
    fitting = groups[0]
    # Use a fixed inner subset. Training never samples these passages.
    held = [batch([row]) for row in groups[1][::4]]
    return fitting, held


@torch.no_grad()
def measure(net, reader, renderer, inventory, held, free_held):
    x, mel, _, _ = inventory
    aligned = torch.stack([loss(net, x, mel, ids)[:2] for ids in held]).mean(0)
    spoken = torch.stack([free_cost(reader, renderer, pack) for pack in free_held]).mean(0)
    return torch.cat((aligned, spoken)).cpu().tolist()


def score(metrics):
    return metrics[0]+.25*metrics[3]+.35*metrics[4]


def fit(state, inventory, extras, free, renderer, parent, held, output, arm, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    extra_rng = np.random.default_rng(seed+500)
    text_rng = np.random.default_rng(seed+1000)
    train_net = load_network(state).cuda().requires_grad_(False)
    reader = load_network(state).cuda().requires_grad_(False)
    if hasattr(train_net, "prominence"):
        del train_net.prominence
    if arm != "local":
        train_net.acoustic_context = AcousticContext(state["width"], WIDTH, arm == "phone").cuda()
        reader.acoustic_context = train_net.acoustic_context
    for name in ("condition", "back", "mel"):
        module = getattr(train_net, name)
        module.requires_grad_(True)
        setattr(reader, name, module)
    params = [p for p in train_net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.00007, fused=True)
    x, target, train, _ = inventory
    fitting, free_held = free
    reference = parent, reference_mix("upper", "cuda")
    check = {0, min(100, steps), min(350, steps), steps}
    # Module initialization differs by arm. Start the aligned draws on the same RNG state.
    torch.manual_seed(seed)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    curve, best = {}, float("inf")
    for step in range(steps+1):
        if step:
            ids = train.sample(4096, rng)
            if step%4 == 0:
                ax, ay, pool, _ = extras[(step//4-1)%len(extras)]
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(seed+step)
                    sample = pool.sample(4096, extra_rng)
                values = loss(train_net, ax, ay, sample, spectral_target=reference)
            else:
                values = loss(train_net, x, target, ids, spectral_target=reference)
            error = values[0]+.35*values[1]
            if step%5 == 0:
                pack = batch([fitting[text_rng.integers(len(fitting))]])
                frame, wave, harmonic = free_cost(reader, renderer, pack)
                error = error+.22*frame+.25*wave+.35*harmonic
            opt.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
        if step not in check:
            continue
        metrics = measure(train_net, reader, renderer, inventory, held, free_held)
        print(arm, seed, step, [round(x, 5) for x in metrics], flush=True)
        curve[step] = metrics
        quality = score(metrics)
        if step and quality < best:
            best, selected = quality, step
            weights = train_net.state_dict()
            checkpoint = dict(state, net={k: weights[k].cpu() for k in state["net"]})
            if arm != "local":
                checkpoint["acoustic_context"] = {
                    "width": WIDTH, "by_phone": arm == "phone",
                    "weights": {k: v.cpu() for k, v in train_net.acoustic_context.state_dict().items()},
                }
            temporary = output.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(output)
    return dict(selected=selected, parameters=sum(p.numel() for p in params), curve=curve,
                seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()//2**20)


def run(args):
    args.output.mkdir(parents=True)
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    if state.get("vocoder") != "vocos" or "acoustic_context" in state:
        raise ValueError("Expected an unaugmented Vocos parent")
    old = features(WORK/"dash-joins", state, VALID)
    extras = [features(folder, state, None, edition)
              for folder, edition in ((args.secret, "secret-agent"), (args.seacole, "seacole"))]
    free = free_cache(args.cache, args.parent)
    print(len(free[0]), "text-clock fitting passages and", len(free[1]), "inner checks", flush=True)
    renderer = Waveform(state)
    parent = load_network(state).cuda().requires_grad_(False)
    if hasattr(parent, "prominence"):
        del parent.prominence
    torch.manual_seed(320)
    rng = np.random.default_rng(320)
    held = [old[-1].sample(4096, rng) for _ in range(20)]
    results = {"parent": digest(args.parent), "runs": {}}
    for arm in args.arms:
        for seed in args.seeds:
            name = f"{arm}-{seed}"
            results["runs"][name] = fit(state, old, extras, free, renderer, parent, held,
                                        args.output/f"{name}.pt", arm, seed, args.steps)
            (args.output/"results.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--secret", type=Path, required=True)
    cli.add_argument("--seacole", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=700)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = cli.parse_args()
    if args.steps < 1 or len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        cli.error("Use a positive step count and unique arms and seeds")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args)
