#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Export Cori's acoustic reader and HiFi-GAN decoder on Linux or macOS."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, frame_inputs, load_network, read_lexicon, vocoder
from inference.models.vocoder import RATE, STEP

ACOUSTIC_SIZES = (384, 1024)
WAVEFORM_LIMIT = 2048
PROBE = "I left the letter beside the blue umbrella."


class Acoustics(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, features, valid):
        return self.network(features, valid > .5)[0]


class Waveform(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, mel):
        return self.decoder.synthesize(mel)


def convert(ct, model, examples, inputs, output, path):
    traced = torch.jit.trace(model.eval().requires_grad_(False), examples)
    with torch.no_grad():
        torch.testing.assert_close(traced(*examples), model(*examples))
    package = ct.convert(traced, convert_to="mlprogram", inputs=inputs,
                         outputs=[ct.TensorType(name=output, dtype=np.float32)],
                         minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    package.save(str(path))
    print(path, flush=True)


def export(args, *, sizes=ACOUSTIC_SIZES):
    import coremltools as ct

    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if state["kind"] != "reading" or state.get("vocoder", "hifi") != "hifi":
        raise ValueError("Expected a neural reading checkpoint with the HiFi-GAN decoder")
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    net = load_network(state).eval()
    lexicon = read_lexicon(args.dictionary)
    with torch.no_grad():
        features = frame_inputs(net, PROBE, lexicon, state)
        active = features.shape[1]
        mel = net(features, torch.ones(1, active, dtype=torch.bool))[0]
    columns = features.shape[2]
    args.output.mkdir()
    for frames in sizes:
        data = torch.nn.functional.pad(features, (0, 0, 0, frames-active))
        valid = (torch.arange(frames)[None] < active).float()
        with torch.no_grad():
            torch.testing.assert_close(net(data, valid.bool())[0][:, :active], mel, atol=.0002, rtol=.0001)
        convert(ct, Acoustics(net), (data, valid), [
            ct.TensorType(name="features", shape=data.shape, dtype=np.float32),
            ct.TensorType(name="valid", shape=valid.shape, dtype=np.float32),
        ], "mel", args.output/f"acoustic-{frames}.mlpackage")
    decoder = Waveform(vocoder("cpu", state))
    shape = (1, ct.RangeDim(lower_bound=1, upper_bound=WAVEFORM_LIMIT, default=128), 80)
    convert(ct, decoder, (mel,), [ct.TensorType(name="mel", shape=shape, dtype=np.float32)],
            "audio", args.output/"waveform.mlpackage")
    with args.checkpoint.open("rb") as file:
        manifest = dict(checkpoint_sha256=file_digest(file, "sha256").hexdigest(),
                        columns=columns, acoustic_frames=sizes, waveform_frames=WAVEFORM_LIMIT,
                        rate=RATE, hop=STEP)
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, default=WORK/"neural/hifigan-inverted.pt")
    cli.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    export(cli.parse_args())
