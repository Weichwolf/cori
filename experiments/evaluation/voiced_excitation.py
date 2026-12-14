# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate stochastic Vocos heads on aligned inventory speech and fresh prose."""

import argparse
import io
import json
from pathlib import Path
import random

import numpy as np
import torch

from experiments.evaluation.voice_detail import measures
from experiments.evaluation.voice_naturalness import matched, short_panel
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocos_harmonics import aligned_mel
from inference.cli import WORK, load_network, read_lexicon, stream_audio, vocoder
from inference.models.reading_excitation import ExcitedDecoder
from inference.models.vocos_decoder import move_centres
from inference.playback.reading_stream import blocks
from inference.readers import DEFAULT


PROMPTS = (
    'Her mother replied, “We can try again tomorrow.”',
    '“Keep walking,” her mother whispered. “Do not turn around. We are nearly home.”',
    'A warm wind moved through the open window.',
    'I remember the sound of her voice on the telephone.',
    'She took a deep breath and slowly opened her eyes.',
    '“Are you sure?” he asked. “I thought it was Thursday.”',
)
CHOICES = {"gain": "fit/gain-48-1602", "joint": "fit/joint-128-1602",
           "noise": "supervised/noise-48-1602", "air": "supervised/joint-128-1602",
           "repeat": "supervised/joint-128-1601"}


def package(root):
    parent = torch.load(WORK/"neural"/(DEFAULT+".pt"), weights_only=True, map_location="cpu")
    readers = {"anchor": parent}
    for name, path in CHOICES.items():
        config = torch.load(root/(path+".pt"), map_location="cpu", weights_only=True)
        readers[name] = dict(parent, excitation=config)
        torch.save(readers[name], root/(name+".pt"))
    return readers


@torch.inference_mode()
def diagnostic(readers):
    parent = readers["anchor"]
    reader = load_network(parent).cuda().eval()
    decoder = vocoder("cuda", parent)
    panel = short_panel()
    results, ratios, mismatch = [], [], []
    for (key, clip, parts), (k, wave, mel) in zip(panel, load(panel), strict=True):
        if key != k:
            raise ValueError("Wrong inventory clock")
        x = aligned_mel(reader, parent["vocab"], clip, parts, mel)
        signals = [wave, decoder(x)[0]]
        hidden = decoder.network.backbone(move_centres(x).transpose(1, 2))
        values = []
        for name in CHOICES:
            model = ExcitedDecoder(decoder, readers[name]["excitation"], key, x)
            result = model(x)[0]
            chunked = torch.cat(list(blocks(x, model)))
            mismatch.append(float((result-chunked).abs().max()*32000))
            signals.append(result)
            active = x.amax(-1) > -4.5
            values.append(float(model.model.ratio(hidden)[active].mean()) if model.model.mode != "gain" else 0.)
        ratios.append(values)
        results.append(measures([np.rint(s.cpu().numpy().clip(-1, 1)*32000) for s in signals]))
    print("peak block error PCM", max(mismatch))
    print("mean ratios", np.mean(ratios, 0).round(4))
    for label, scores in zip(("original", *readers), np.mean(results, 0), strict=True):
        print(label, scores.round(4))


@torch.inference_mode()
def audition(root, readers, seed):
    rng = random.Random(seed)
    folder = root/"modern"
    folder.mkdir()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    key = []
    for i, text in enumerate(PROMPTS):
        waves = {}
        for label in ("anchor", "joint", "noise", "air"):
            raw = b"".join(stream_audio(io.BytesIO(text.encode()), lex, readers[label]))
            waves[label] = np.frombuffer(raw, "<i2")
        if len({len(x) for x in waves.values()}) != 1:
            raise ValueError("Changed duration")
        key.append(matched(folder/str(i), waves, rng))
    (folder/"key.json").write_text(json.dumps(key))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    models = package(args.root)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        diagnostic(models)
        audition(args.root, models, args.seed)
