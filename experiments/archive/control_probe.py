# SPDX-License-Identifier: GPL-3.0-only
"""Compare every controller on common inventory windows and fit free controls."""

import argparse
from pathlib import Path

import torch

from experiments.archive.control_net import Controller, Distance, WINDOW, dataset
from experiments.archive.control_synth import KINDS, Synth


def probe(folder, models, steps, batch):
    vocab, x, pcm, train_ids, validation_ids = dataset(folder, "cuda")
    torch.manual_seed(411)
    def sample(ids):
        starts = ids[torch.randint(len(ids), (batch,), device=x.device)]
        return starts[:, None]+torch.arange(WINDOW, device=x.device)
    # Never optimize on validation audio. Use the same training windows across engines.
    train = sample(train_ids)
    val = [sample(validation_ids) for _ in range(12)]
    metric = Distance(x.device)
    for kind in KINDS:
        path = models/(kind+".pt")
        if not path.exists():
            continue
        state = torch.load(path, weights_only=True, map_location=x.device)
        if state["vocab"] != vocab or state["kind"] != kind:
            raise ValueError("Controller and inventory disagree")
        net = Controller(len(vocab)+1, kind).to(x.device)
        net.load_state_dict(state["net"])
        net.eval()
        synth = Synth(kind, x.device, state["tables"])
        with torch.no_grad():
            def compare(index):
                controls = net(x[index][..., :-1])[0]
                return metric(synth(controls), pcm[index].flatten(1))
            scores = torch.stack([compare(i) for i in val])
            base = net(x[train][..., :-1])[0]
        # Hold the bank fixed and optimize log gain and pitch offsets.
        delta = torch.zeros_like(base, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=.06)
        ref = pcm[train].flatten(1)
        for i in range(steps+1):
            hz = (base[..., :1]*(.1*delta[..., :1]).exp()).clamp(85, 420)
            gains = (base[..., 1:65]+delta[..., 1:65]).clamp(-15, 1)
            weights = base[..., 65:]
            if weights.size(-1):
                weights = (weights.log()+delta[..., 65:]).softmax(-1)
            loss = metric(synth(torch.cat((hz, gains, weights), -1)), ref)
            if i == 0:
                initial = loss.item()
            if i < steps:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        print(kind, state["step"], "validation", round(scores.mean().item(), 4),
              "training", round(initial, 4), "optimized", round(loss.item(), 4), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("models", type=Path)
    cli.add_argument("--steps", type=int, default=250)
    cli.add_argument("--batch", type=int, default=48)
    opt = cli.parse_args()
    if min(opt.steps, opt.batch) < 1:
        cli.error("Expected positive steps and batch size")
    probe(opt.data, opt.models, opt.steps, opt.batch)
