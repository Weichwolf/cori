# SPDX-License-Identifier: GPL-3.0-only
"""Self-contained model loading for CUDA, Core ML and CPU playback."""

from hashlib import file_digest
import json
import platform
import sys

import numpy as np
import torch
from torch import nn

from inference.backends.reading_coreml import CoreMLReader


def decode(value):
    if isinstance(value, dict):
        if "dict" in value:
            return {k: decode(v) for k, v in value["dict"]}
        return tuple(decode(v) for v in value["tuple"])
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


class Frontend(nn.Module):
    """Objects used by the original text logic with numerical graphs externalized."""

    def __init__(self, state, air_width):
        super().__init__()
        from inference.models.reading_context import Context
        from inference.models.reading_forms import Forms

        self.register_parameter("device_anchor", nn.Parameter(torch.empty(0), requires_grad=False))
        self.roles = Context(state["roles"])
        self.forms = Forms(state["forms"])
        self.air_width = air_width


class CompleteReader(CoreMLReader):
    exported = True

    def __init__(self, folder, manifest):
        super().__init__(folder/"audio", None, None)
        if self.source_digest != manifest["checkpoint_sha256"]:
            raise ValueError("The acoustic and frontend packages have different source checkpoints")
        self.graph_folder = folder/"graphs"
        config = json.loads((folder/"frontend.json").read_bytes())
        self.graphs = config["graphs"]
        self.state = decode(config["state"])
        self.air_width = config["air_width"]

    def frontend(self):
        return Frontend(self.state, self.air_width).eval()

    def evaluate(self, name, _build, inputs):
        if name not in self.graphs:
            raise ValueError(f"Missing Core ML graph {name}")
        if name not in self.models:
            self.models[name] = self.load(str(self.graph_folder/f"{name}.mlpackage"), compute_units=self.units)
        arrays = {f"input_{i}": np.ascontiguousarray(value.detach().cpu().numpy(),
                                                   dtype=np.int32 if integer else np.float32)
                  for i, (value, integer) in enumerate(zip(inputs, self.graphs[name], strict=True))}
        result = self.models[name].predict(arrays)["result"]
        return torch.from_numpy(result)


def apple_silicon():
    return sys.platform == "darwin" and platform.machine() == "arm64"


class Bundle:
    def __init__(self, folder):
        self.folder = folder
        self.assets = folder/"assets"
        self.manifest = json.loads((folder/"bundle.json").read_bytes())
        if self.manifest["format"] != 1:
            raise ValueError("Unsupported Cori bundle format")

    def verify(self):
        for name, expected in self.manifest["files"].items():
            with (self.folder/name).open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError(f"Cori bundle checksum mismatch: {name}")

    def reader(self, requested):
        kind = requested
        if kind == "auto":
            if apple_silicon():
                try:
                    import coremltools
                except ImportError:
                    kind = "cpu"
                else:
                    if coremltools.models.model._MLModelProxy is not None:
                        kind = "coreml"
                    else:
                        kind = "cpu"
            else:
                kind = "cuda" if torch.cuda.is_available() else "cpu"
        if kind == "coreml":
            if not apple_silicon():
                raise ValueError("The complete Core ML reader requires Apple silicon macOS")
            backend = CompleteReader(self.folder, self.manifest)
            return kind, backend.state, backend
        if kind == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        path = self.assets/"reader.pt"
        with path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != self.manifest["checkpoint_sha256"]:
                raise ValueError("The bundled PyTorch checkpoint has changed")
        return kind, torch.load(path, map_location="cpu", weights_only=True), None
