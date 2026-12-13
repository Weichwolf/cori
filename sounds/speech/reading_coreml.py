# SPDX-License-Identifier: GPL-3.0-only
"""Run exported acoustic and waveform models through the macOS Core ML runtime."""

from hashlib import file_digest
import json
import sys

import numpy as np
import torch

from vocoder import RATE, STEP


class CoreMLReader:
    def __init__(self, folder, checkpoint, fallback_decoder):
        if sys.platform != "darwin":
            raise ValueError("Core ML playback requires macOS. Linux can export the packages.")
        try:
            import coremltools as ct
        except ImportError as exc:
            raise ValueError("Install coremltools in the macOS Python environment") from exc
        with (folder/"manifest.json").open() as file:
            manifest = json.load(file)
        with checkpoint.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != manifest["checkpoint_sha256"]:
                raise ValueError("The Core ML packages were exported from a different checkpoint")
        if (manifest["rate"], manifest["hop"]) != (RATE, STEP):
            raise ValueError("Unexpected Core ML audio format")
        self.folder = folder
        self.sizes = tuple(manifest["acoustic_frames"])
        self.columns = manifest["columns"]
        self.waveform_limit = manifest["waveform_frames"]
        self.fallback_decoder = fallback_decoder
        self.models = {}
        self.load = ct.models.MLModel
        self.units = ct.ComputeUnit.ALL

    def model(self, name):
        if name not in self.models:
            self.models[name] = self.load(str(self.folder/f"{name}.mlpackage"), compute_units=self.units)
        return self.models[name]

    def acoustics(self, network, features, valid):
        _, n, columns = features.shape
        if columns != self.columns:
            raise ValueError("Core ML frontend and model feature counts differ")
        size = next((size for size in self.sizes if size >= n), None)
        if size is None:
            return network(features, valid)[0]
        data = np.zeros((1, size, columns), dtype=np.float32)
        data[:, :n] = features.cpu().numpy()
        mask = np.zeros((1, size), dtype=np.float32)
        mask[:, :n] = valid.cpu().numpy()
        mel = self.model(f"acoustic-{size}").predict({"features": data, "valid": mask})["mel"]
        return torch.from_numpy(mel[:, :n])

    def __call__(self, mel):
        n = mel.shape[1]
        if n > self.waveform_limit:
            return self.fallback_decoder()(mel)
        audio = self.model("waveform").predict({"mel": mel.contiguous().cpu().numpy()})["audio"]
        if audio.shape != (1, n*STEP):
            raise ValueError("Unexpected Core ML waveform length")
        return torch.from_numpy(audio)
