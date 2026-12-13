#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare final pitch residuals on grouped inventory question clauses."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, SILENCE, frame_inputs, load_network, read_lexicon
from training.corpus.control_data import check
from training.corpus.splits import VALID
from inference.models.reading_questions import CENTS, FRAMES, features
from inference.models.vocoder import RATE, STEP


def units(held=False):
    for name, rows in json.loads((WORK/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if (track in VALID) != held:
            continue
        for a, b, _, _, words, mark, _ in rows:
            if mark == "?":
                yield name, a, b, words


@torch.inference_mode()
def examples(state):
    net = load_network(state).cuda()
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    for name, a, b, words in units():
        x = frame_inputs(net, " ".join(words)+"?", lexicon, state).cuda()
        _, _, pitch, voice, _ = net(x, torch.ones_like(x[..., 0], dtype=torch.bool))
        active = (voice > 0) & (x[..., 2] != state["vocab"][SILENCE])
        base = pitch[active].cpu().numpy()[::-1]/CENTS
        with np.load(WORK/"control-all"/(name+".npz")) as row:
            hz = row["f0"][a:b]
            hz = hz[(hz > 0) & (row["labels"][row["idx"][a:b]] != SILENCE)]
        clock = np.arange(FRAMES)*(100*STEP/RATE)
        if len(hz) <= clock[-1] or len(base) < FRAMES:
            continue
        target = 1200*np.log2(np.interp(clock, np.arange(len(hz)), hz[::-1])/194)
        yield int(name.split("-")[0]), features(words), base[:FRAMES], target


def fit(x, y):
    # Fit three linear heads together, with a robust loss and temporal regularization.
    weights = torch.zeros(3, 6, FRAMES, device=x.device, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=.04)
    masks = x.new_tensor([[1, 0, 0, 0, 0, 0], [1]*3+[0]*3, [1]*6])
    design = masks[:, None]*x
    design[0, :, 0] = 1
    taper = torch.linspace(1, 0, FRAMES, device=x.device).mul(3).clamp_max(1)
    for _ in range(150):
        curves = weights*taper
        error = torch.nn.functional.smooth_l1_loss(
            design @ curves, (y/300).expand(3, -1, -1), beta=.65)
        loss = error+.025*weights.square().mean()+.3*curves.diff().square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    result = weights.detach()*taper*masks[:, :, None]*300
    result[0, 1:3] = result[0, 0].clone()
    return result


def movement(y):
    return y[..., :4].mean(-1)-y[..., 10:].mean(-1)


def listen(base, output, seed):
    """Freeze both text-only readings before opening any validation waveforms."""
    from scipy.signal import resample_poly
    from inference.playback.wav import write_pcm
    from experiments.evaluation.listening_pairs import normalize, pairs
    from experiments.evaluation.modern_readings import render

    rows = [row for row in units(held=True) if features(row[-1])[0]]
    cases = [(f"q{i}", " ".join(words)+"?") for i, (_, _, _, words) in enumerate(rows)]
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    root = output/"listen"
    render("attention", base, root/"base", lexicon, cases)
    render("attention", output/"aux", root/"aux", lexicon, cases)
    pairs(root/"base", root/"aux", root/"blind", seed)
    for (key, _), (name, a, b, _) in zip(cases, rows):
        with np.load(WORK/"control-all"/(name+".npz")) as row:
            audio = row["x"][160*a:160*b].astype(float)
        path = root/(key+".wav")
        write_pcm(resample_poly(audio, 441, 320), path, 22050)
        parts = [normalize(path), np.zeros(11025), normalize(root/"blind"/path.name)]
        write_pcm(np.concatenate(parts), path, 22050)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--listen-seed", type=int, help="Also render validation comparisons")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        parser.error("Use a fresh output directory")
    state = torch.load(args.base/"attention.pt", map_location="cpu", weights_only=True)
    if "questions" in state:
        parser.error("Expected an uncorrected acoustic model")
    track, x, base, target = [torch.tensor(np.array(v), device="cuda", dtype=torch.float32)
                              for v in zip(*examples(state))]
    predictions = base.expand(4, -1, -1).clone()
    for k in range(5):
        test = track % 5 == k
        curves = fit(x[~test], (target-base)[~test])
        predictions[1:, test] += x[test] @ curves
    curves = fit(x, target-base).cpu()
    print("rows, frame MAE, movement MAE, rises above 100 cents")
    for label, mask in zip(("all", "aux", "wh", "other"),
                           [track >= 0, *x[:, :3].bool().T]):
        print(label, int(mask.sum()), "observed rises", int((movement(target[mask]) > 100).sum()))
        for name, y in zip(("base", "common", "type", "length"), predictions):
            print(name, round(float((y-target)[mask].abs().mean()), 2),
                  round(float((movement(y)-movement(target))[mask].abs().mean()), 2),
                  int((movement(y[mask]) > 100).sum()))
    aux = curves[2].clone()
    aux[[1, 2, 4, 5]] = 0
    for name, head in zip(("common", "type", "length", "aux"), [*curves, aux]):
        folder = args.output/name
        folder.mkdir(parents=True, exist_ok=False)
        torch.save(dict(state, questions=head), folder/"attention.pt")
        print(name, head[:, ::4].round().int().tolist())
    if args.listen_seed is not None:
        listen(args.base, args.output, args.listen_seed)


if __name__ == "__main__":
    main()
