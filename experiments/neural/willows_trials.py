#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare matched acoustic continuations with and without new inventory chapters."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network
from training.corpus.clause_batches import load
from training.corpus.splits import VALID
from training.fit.reading_net import loss
from training.corpus.prepare_willows import EDITIONS


def text_waveform(net, wave, frames):
    from inference.models.vocos_decoder import move_centres

    valid = torch.ones(frames.shape[:2], device=frames.device, dtype=torch.bool)
    mel = net(frames, valid)[0]
    return wave(move_centres(mel).transpose(1, 2))[0]


@torch.no_grad()
def periodicity_inventory(source, state):
    from experiments.neural.acoustic_boundaries import waveform_periodicity_target
    from experiments.neural.retime_freeze import panel, split
    from inference.models.vocos_decoder import VocosDecoder

    expected = {key: (name, parts) for key, name, parts, _, _ in panel()}
    frozen = {}
    for shard in range(3):
        for key, name, parts, frames in torch.load(source/f"x{shard}.pt", map_location="cpu", weights_only=True):
            if key in frozen or expected.get(key) != (name, parts):
                raise ValueError(f"Unexpected inventory controls for {key}")
            frozen[key] = frames[None].cuda()
    if frozen.keys() != expected.keys():
        raise ValueError("Incomplete frozen inventory controls")

    parent = load_network(state).cuda().eval().requires_grad_(False)
    wave = VocosDecoder("cuda").network.requires_grad_(False)
    groups = [[], []]
    held = [key for key, (name, _) in expected.items() if split(name) == 1]
    validation = set(held[::4])
    silence = state["vocab"]["#"]
    for key, (name, _) in expected.items():
        fold = split(name)
        if fold == 1 and key not in validation:
            continue
        frames = frozen[key]
        signal = text_waveform(parent, wave, frames)
        target = waveform_periodicity_target(signal, frames[0, :, 2] != silence)
        groups[fold].append((frames, target))
    for fold, group in enumerate(groups):
        print("Periodicity", fold, len(group), "passages",
              sum(int(target[-1].sum()) for _, target in group), "frames", flush=True)
    return wave, groups[0], groups[1]


def features(root, state, validation, edition="willows", selected_tracks=None):
    units = root/"clause-units.json"
    if validation is None:
        _, _, offset, development, count = EDITIONS[edition]
        inventory = set(range(offset+1, offset+count+1))-development
        tracks = {int(name.partition("-")[0]) for name in json.loads(units.read_bytes())}
        if not tracks or not tracks <= inventory:
            raise ValueError(f"Expected only {edition} inventory units")
        if selected_tracks is not None and not set(selected_tracks) <= tracks:
            raise ValueError("Selected tracks are not all present in the prepared inventory")
    return load(root/"control-all", units, "cuda", validation, root/"mel22",
                sentences=True, join_validation=True, vocabulary=state["vocab"],
                selected_tracks=selected_tracks)[1:]


def reference_mix(mode, device):
    bands = torch.arange(80, device=device, dtype=torch.float32)
    if mode == "uniform":
        return torch.full_like(bands, .5)
    upper = (.5+(bands-39.5)/32).clamp(.1, .9)
    if mode == "upper":
        return upper
    if mode == "lower":
        return upper.flip(0)
    raise ValueError(f"Unknown spectral target mode {mode!r}")


def train(state, old, new, output, steps, seed, edition="willows", selected_tracks=None,
          *, periodic=None, periodicity_weight=0., target_mode=None, supplement=None):
    net = load_network(state).cuda().eval().requires_grad_(False)
    if hasattr(net, "prominence"):
        # Aligned sentence inputs have no text-inferred pitch correction channel.
        del net.prominence
    spectral_target = (deepcopy(net), reference_mix(target_mode, "cuda")) if target_mode else None
    for part in (net.condition, net.back, net.mel):
        part.requires_grad_(True)
    if periodic is not None:
        from experiments.neural.acoustic_boundaries import lost_periodicity

        wave, fitting, inner = periodic
        # The second view keeps the text-time input layout, including pitch accents.
        reader = load_network(state).cuda().eval().requires_grad_(False)
        reader.condition, reader.back, reader.mel = net.condition, net.back, net.mel
        text_samples = np.random.default_rng(seed+800)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, fused=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    x, target, training, validation = old
    additions = [new] if new is not None else []
    if supplement is not None:
        additions.append(supplement[1])
    torch.manual_seed(320)
    samples = np.random.default_rng(320)
    held = [validation.sample(4096, samples) for _ in range(24)]
    samples = np.random.default_rng(seed)
    torch.manual_seed(seed)

    for step in range(steps+1):
        if step:
            old_batch = training.sample(4096, samples)
            if additions and step%4 == 0:
                # Draw the same old-corpus batches in both arms.
                extra_x, extra_targets, sampler, _ = additions[(step//4-1)%len(additions)]
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(seed+step)
                    extra = sampler.sample(4096, np.random.default_rng(seed+step))
                values = loss(net, extra_x, extra_targets, extra, spectral_target=spectral_target)
            else:
                values = loss(net, x, target, old_batch, spectral_target=spectral_target)
            opt.zero_grad(set_to_none=True)
            error = values[0]+.35*values[1]
            if periodic is not None and step%4 == 0:
                frames, expected = fitting[text_samples.integers(len(fitting))]
                waveform = text_waveform(reader, wave, frames)
                error = error+periodicity_weight*lost_periodicity(waveform, expected)
            error.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
        if step in {0, 50, steps} or step%100 == 0:
            with torch.no_grad():
                metrics = torch.stack([loss(net, x, target, batch) for batch in held]).mean(0)
            print(seed, step, metrics[:2].tolist(), round(time.monotonic()-start, 2),
                  round(torch.cuda.max_memory_allocated()/2**20), "MiB", flush=True)
        if periodic is not None and step in {0, 300, 1200, steps}:
            with torch.no_grad():
                measured = torch.stack([lost_periodicity(text_waveform(reader, wave, frames), target)
                                        for frames, target in inner]).mean()
            print("Periodicity validation", seed, step, round(float(measured), 6), flush=True)
    weights = net.state_dict()
    trial = {"seed": seed, "steps": steps, "edition": edition if new is not None else None,
             "added_inventory_every": 4 if new is not None else 0, "selected_tracks": selected_tracks}
    if supplement is not None:
        trial["alternating_edition"] = supplement[0]
    if periodic is not None:
        trial["periodicity_weight"] = periodicity_weight
    if target_mode is not None:
        trial["spectral_target"] = target_mode
    model = dict(state, net={key: weights[key].cpu() for key in state["net"]}, corpus_trial=trial)
    torch.save(model, output/"neural.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--inventory", "--willows", type=Path,
                     help="Include the prepared additional inventory every fourth step")
    cli.add_argument("--edition", choices=EDITIONS, default="willows")
    cli.add_argument("--tracks", nargs="+", type=int, help="Restrict the additional inventory to these track IDs")
    cli.add_argument("--supplement", nargs=2, metavar=("EDITION", "INVENTORY"),
                     help="Alternate the additional batches between the primary and this inventory")
    cli.add_argument("--parent", type=Path, default=WORK/"neural/neural.pt")
    cli.add_argument("--steps", type=int, default=300)
    cli.add_argument("--seeds", type=int, nargs="+", default=[573, 574])
    trials = cli.add_mutually_exclusive_group()
    trials.add_argument("--periodicity-controls", type=Path,
                        help="Compare weights 2 and 8 using frozen inventory text controls")
    trials.add_argument("--spectral-targets", action="store_true",
                        help="Compare plain and band-weighted targets from the recording and the parent")
    trials.add_argument("--spectral-target", choices=("uniform", "upper", "lower"),
                        help="Fit using a single weighting of recording and parent targets")
    args = cli.parse_args()
    if args.steps < 1 or len(args.seeds) != len(set(args.seeds)):
        cli.error("Expected positive steps and distinct seeds")
    if args.tracks and not args.inventory:
        cli.error("Track selection requires an additional inventory")
    if args.supplement and (not args.inventory or args.supplement[0] not in EDITIONS):
        cli.error("A supplemental edition requires a primary inventory and a known edition")
    args.output.mkdir()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    parent = torch.load(args.parent, weights_only=True, map_location="cpu")
    old = features(WORK/"dash-joins", parent, VALID)
    new = features(args.inventory, parent, None, args.edition, args.tracks) if args.inventory else None
    supplement = None
    if args.supplement:
        edition, inventory = args.supplement
        supplement = (edition, features(Path(inventory), parent, None, edition))
    periodic = periodicity_inventory(args.periodicity_controls, parent) if args.periodicity_controls else None
    if periodic is not None:
        runs = [(f"periodicity-{w:g}", w, None) for w in (2., 8.)]
    elif args.spectral_targets:
        runs = [("plain", 0., None), *((m, 0., m) for m in ("uniform", "upper", "lower"))]
    else:
        runs = [("", 0., args.spectral_target)]
    for label, weight, mode in runs:
        run = args.output/label
        run.mkdir(exist_ok=True)
        for seed in args.seeds:
            folder = run/str(seed)
            folder.mkdir()
            train(parent, old, new, folder, args.steps, seed, args.edition, args.tracks,
                  periodic=periodic, periodicity_weight=weight, target_mode=mode, supplement=supplement)
