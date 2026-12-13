#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare matched acoustic continuations with and without new inventory chapters."""

import argparse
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


def train(state, old, new, output, steps, seed, edition="willows", selected_tracks=None):
    net = load_network(state).cuda().eval().requires_grad_(False)
    if hasattr(net, "prominence"):
        # Aligned sentence inputs have no text-inferred pitch correction channel.
        del net.prominence
    for part in (net.condition, net.back, net.mel):
        part.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, fused=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    x, target, training, validation = old
    torch.manual_seed(320)
    samples = np.random.default_rng(320)
    held = [validation.sample(4096, samples) for _ in range(24)]
    samples = np.random.default_rng(seed)
    torch.manual_seed(seed)

    for step in range(steps+1):
        if step:
            old_batch = training.sample(4096, samples)
            if new is not None and step%4 == 0:
                # Draw the same old-corpus batches in both arms.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(seed+step)
                    extra = new[2].sample(4096, np.random.default_rng(seed+step))
                values = loss(net, new[0], new[1], extra)
            else:
                values = loss(net, x, target, old_batch)
            opt.zero_grad(set_to_none=True)
            (values[0]+.35*values[1]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
        if step in {0, 50, steps} or step%100 == 0:
            with torch.no_grad():
                metrics = torch.stack([loss(net, x, target, batch) for batch in held]).mean(0)
            print(seed, step, metrics[:2].tolist(), round(time.monotonic()-start, 2),
                  round(torch.cuda.max_memory_allocated()/2**20), "MiB", flush=True)
    weights = net.state_dict()
    trial = {"seed": seed, "steps": steps, "edition": edition if new is not None else None,
             "added_inventory_every": 4 if new is not None else 0, "selected_tracks": selected_tracks}
    model = dict(state, net={key: weights[key].cpu() for key in state["net"]}, corpus_trial=trial)
    torch.save(model, output/"neural.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--inventory", "--willows", type=Path,
                     help="Include the prepared additional inventory every fourth step")
    cli.add_argument("--edition", choices=EDITIONS, default="willows")
    cli.add_argument("--tracks", nargs="+", type=int, help="Restrict the additional inventory to these track IDs")
    cli.add_argument("--steps", type=int, default=300)
    cli.add_argument("--seeds", type=int, nargs="+", default=[573, 574])
    args = cli.parse_args()
    if args.steps < 1 or len(args.seeds) != len(set(args.seeds)):
        cli.error("Expected positive steps and distinct seeds")
    if args.tracks and not args.inventory:
        cli.error("Track selection requires an additional inventory")
    args.output.mkdir()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    parent = torch.load(WORK/"neural/neural.pt", weights_only=True, map_location="cpu")
    old = features(WORK/"dash-joins", parent, VALID)
    new = features(args.inventory, parent, None, args.edition, args.tracks) if args.inventory else None
    for seed in args.seeds:
        folder = args.output/str(seed)
        folder.mkdir()
        train(parent, old, new, folder, args.steps, seed, args.edition, args.tracks)
