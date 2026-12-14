#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Export every learned stage used by the selected audiobook reader."""

import argparse
from hashlib import file_digest
import io
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network, read_lexicon, stream_audio
from inference.backends.reading_graphs import installed
from training.export.export_coreml import export as export_acoustic
from inference.models.vocoder import CHECKPOINT

PROBE = (
    "Nobody was expecting the second delivery, which arrived an hour before lunch.\n\n"
    "“Have you read the letter?” she asked. “I read it on the way to work,” said the driver. "
    "“Could you put the bag on the table and turn the light off?”\n"
    "“No,” she replied. “I meant the blue one, not the green one.”\n\n"
    "“Wait here. I will be back soon.”\n"
    "There was a pause, and then the telephone rang. "
    "He stopped in the middle of the room to read the notice again.\n"
)

# Every name here must be exercised by the capture. Omitted dimensions
# keep the size traced from the source model.
AXES = {
    "text_encoder": [("groups", "tokens")],
    "phone_clock": [("phones",)],
    "roles": [("words",)],
    "form_the": [()],
    "form_to": [()],
    "form_and": [()],
    "boundaries": [("groups", "words"), ("groups", "words")],
    "boundary_prior": [("words",)],
    "continuous_period": [("words",)],
    "punctuation": [("words",)],
    "paragraph": [()],
    "segments": [("groups", "phones"), ("groups", "phones"), ("words",), ("groups", "phones")],
    "prominence": [("groups", "words"), ("groups", "words")],
    "cadence": [("words",)],
    "cadence_gain": [("words",)],
    "reporting": [("words",)],
    "inverted_reporting": [("words",)],
    "breath": [(None, "frames"), (None, "frames"), (None, "frames")],
}
LIMITS = {"groups": 192, "tokens": 512, "words": 512, "phones": 2048, "frames": 4096}


class Capture:
    exported = False

    def __init__(self):
        self.graphs = {}

    def evaluate(self, name, build, inputs):
        if name not in self.graphs:
            self.graphs[name] = (build(), inputs)
        return self.graphs[name][0](*inputs)


class TypedInputs(nn.Module):
    """Core ML inputs are float32 or int32. Restore the original Torch types."""

    def __init__(self, model, inputs):
        super().__init__()
        self.model = model
        self.dtypes = [x.dtype for x in inputs]

    def forward(self, *inputs):
        return self.model(*(x.to(dtype) for x, dtype in zip(inputs, self.dtypes, strict=True)))


def convert(ct, name, model, inputs, output):
    bindings = {}
    examples, specs = [], []
    for i, (x, axes) in enumerate(zip(inputs, AXES[name], strict=True)):
        shape = list(x.shape)
        for axis, symbol in enumerate(axes):
            if symbol is None:
                continue
            if symbol not in bindings:
                bindings[symbol] = ct.RangeDim(1, LIMITS[symbol], default=shape[axis])
            shape[axis] = bindings[symbol]
        dtype = np.int32 if x.dtype == torch.int64 else np.float32
        examples.append(x.detach().clone().to(torch.int32 if dtype == np.int32 else torch.float32))
        specs.append(ct.TensorType(name=f"input_{i}", shape=tuple(shape), dtype=dtype))
    wrapper = TypedInputs(model, inputs).eval().requires_grad_(False)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, tuple(examples), check_trace=False)
        torch.testing.assert_close(traced(*examples), wrapper(*examples))
    precision = ct.precision.FLOAT16 if name in ("text_encoder", "breath") else ct.precision.FLOAT32
    converted = ct.convert(traced, convert_to="mlprogram", inputs=specs, compute_precision=precision,
                           outputs=[ct.TensorType(name="result", dtype=np.float32)],
                           minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    converted.save(str(output/f"{name}.mlpackage"))
    print(name, flush=True)
    return [x.dtype == torch.int64 for x in inputs]


def metadata(value):
    """Retain static configuration and list/tuple semantics without model tensors."""
    if torch.is_tensor(value):
        return None
    if isinstance(value, dict):
        return {"dict": [[k, metadata(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [metadata(v) for v in value]}
    if isinstance(value, list):
        return [metadata(v) for v in value]
    return value


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def bundle_bert(target):
    from safetensors.torch import save_file
    from inference.models.reading_semantics import encoder
    shutil.copyfile(WORK/"bert/vocab.txt", target/"vocab.txt")
    save_file(encoder("cpu")[1], target/"model.safetensors")
    hashes = {name: digest(target/name) for name in ("vocab.txt", "model.safetensors")}
    (target/"checksums.json").write_text(json.dumps(hashes, indent=2)+"\n")


def write_manifest(output, checkpoint):
    hashes = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*"))
              if p.is_file() and p != output/"bundle.json"}
    data = dict(format=1, checkpoint_sha256=digest(checkpoint), files=hashes)
    (output/"bundle.json").write_text(json.dumps(data, indent=2)+"\n")


def export(args):
    import coremltools as ct

    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    lex = read_lexicon(args.dictionary)
    capture = Capture()
    with installed(capture):
        for _ in stream_audio(io.BytesIO(PROBE.encode()), lex, state):
            pass
    missing = AXES.keys()-capture.graphs.keys()
    if not state.get("waveform_turns", {}).get("continuous"):
        missing.discard("continuous_period")
    unknown = capture.graphs.keys()-AXES.keys()
    # Some pronunciation choices use a deterministic rule with no weights.
    missing -= {f"form_{word}" for word, weights in state["forms"]["weights"].items() if not weights}
    if missing or unknown:
        raise ValueError(f"Incomplete speech graph capture. Missing {sorted(missing)}. Unknown {sorted(unknown)}.")
    args.output.mkdir()
    (args.output/"graphs").mkdir()
    specs = {name: convert(ct, name, *capture.graphs[name], args.output/"graphs") for name in sorted(capture.graphs)}
    export_acoustic(argparse.Namespace(checkpoint=args.checkpoint, dictionary=args.dictionary,
                                       output=args.output/"audio"), sizes=(384, 1024, 2048))
    assets = args.output/"assets"
    (assets/"bert").mkdir(parents=True)
    bundle_bert(assets/"bert")
    shutil.copyfile(args.checkpoint, assets/"reader.pt")
    shutil.copyfile(CHECKPOINT, assets/"generator.ckpt")
    shutil.copyfile(args.dictionary, assets/"pronunciation.dict")
    shutil.copyfile(WORK/"hard20/stress.dict", assets/"stress.dict")
    frontend = dict(graphs=specs, state=metadata(state), air_width=load_network(state).air.wave.in_channels)
    (args.output/"frontend.json").write_text(json.dumps(frontend, ensure_ascii=False)+"\n")
    write_manifest(args.output, args.checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=WORK/"neural/hifigan-inverted.pt")
    parser.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    export(parser.parse_args())
