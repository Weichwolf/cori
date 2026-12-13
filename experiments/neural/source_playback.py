#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze source balance variants from the same text, controls and vocoder output."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import records
from experiments.evaluation.modern_readings import ROOT, novel
from experiments.neural.transition_playback import WORK, RATE, STEP, blend, texture, load_network, read_lexicon, frame_inputs, vocoder, write_pcm
from inference.models.reading_relative import envelope
from inference.models.reading_source import Balance, render


def ensemble(path, device):
    config = torch.load(path, map_location="cpu", weights_only=True)
    models = []
    for weights in config["states"]:
        net = Balance(config["width"],config["separate"])
        net.load_state_dict(weights)
        models.append(net.to(device).eval())
    return models


@torch.inference_mode()
def freeze(folder, cases, paths, device):
    parent = WORK/"paragraph/32/attention.pt"
    state = torch.load(parent, weights_only=True, map_location="cpu")
    net = load_network(state).to(device)
    decoder = vocoder(device, state)
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    variants = dict(base=[])
    variants.update({path.stem: ensemble(path,device) for path in paths})
    folder.mkdir()
    reports = {}
    base = hashlib.sha256(parent.read_bytes()).hexdigest()
    for mode, path in zip(variants,[None,*paths],strict=True):
        (folder/mode).mkdir()
        digest = base if path is None else hashlib.sha256(base.encode()+path.read_bytes()).hexdigest()
        reports[mode] = dict(sha256=digest, cases={})
    for key, text in cases:
        frames = frame_inputs(net,text,lexicon,state)
        x = frames.to(device)
        mel, _, f0, voiced, _ = net(x, torch.ones(x.shape[:2], device=device,dtype=torch.bool))
        pitch = torch.stack((f0,voiced.sigmoid()),-1)
        wave = blend(decoder(mel), texture(net,text,frames,mel))[0]
        level = envelope(text,frames,state["relative"])
        if level is not None:
            wave = wave*level.to(device)
        np.save(folder/(key+".npy"),frames[0].numpy())
        for mode, models in variants.items():
            if models:
                db = torch.stack([model(mel,pitch)[0] for model in models]).mean(0)
                db[x[0,:,2] == state["vocab"]["#"]] = 0
                np.save(folder/mode/(key+".npy"),db.cpu().numpy())
                y = render(wave,db)
            else:
                y = wave
            write_pcm(y.cpu().numpy(),folder/mode/(key+".wav"),RATE)
            reports[mode]["cases"][key] = dict(text=text,seconds=len(y)/RATE)
    for mode,report in reports.items():
        (folder/mode/"report.json").write_text(json.dumps(report,indent=2))
    print("frozen",len(cases),list(variants),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--book",action="store_true")
    cli.add_argument("--prompts", type=Path, default=ROOT/"experiments/protocols/modern-source.json")
    args = cli.parse_args()
    torch.set_num_threads(1)
    work = WORK/"dash-joins"
    if args.book:
        cases = [(f"{name}-{g[0][0]}", text) for name,g,text,q in records(work)]
    else:
        cases = json.loads(args.prompts.read_bytes())["cases"]
        novel(cases,work/"four-books/clips.json")
    freeze(args.output,cases,args.models,"cuda" if torch.cuda.is_available() else "cpu")
