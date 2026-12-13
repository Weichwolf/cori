# SPDX-License-Identifier: GPL-3.0-only
"""Run exported acoustic and waveform models through the macOS Core ML runtime."""

from hashlib import file_digest
import json
import sys

import numpy as np
import torch

from inference.models.vocoder import RATE, STEP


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
        if checkpoint is not None:
            with checkpoint.open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != manifest["checkpoint_sha256"]:
                    raise ValueError("The Core ML packages were exported from a different checkpoint")
        if (manifest["rate"], manifest["hop"]) != (RATE, STEP):
            raise ValueError("Unexpected Core ML audio format")
        self.folder = folder
        self.sizes = tuple(manifest["acoustic_frames"])
        self.columns = manifest["columns"]
        self.source_digest = manifest["checkpoint_sha256"]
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
        if size is None and self.fallback_decoder is not None:
            return network(features, valid)[0]
        if size is None:
            # This path is for exceptionally long sentence windows. Keep each
            # window's context and discard the overlap from its output.
            context = 256
            block = self.sizes[-1]-2*context
            result = []
            for start in range(0, n, block):
                end = min(n, start+block)
                left, right = max(0, start-context), min(n, end+context)
                mel = self.acoustics(network, features[:, left:right], valid[:, left:right])
                result.append(mel[:, start-left:end-left])
            return torch.cat(result, dim=1)
        data = np.zeros((1, size, columns), dtype=np.float32)
        data[:, :n] = features.cpu().numpy()
        mask = np.zeros((1, size), dtype=np.float32)
        mask[:, :n] = valid.cpu().numpy()
        mel = self.model(f"acoustic-{size}").predict({"features": data, "valid": mask})["mel"]
        return torch.from_numpy(mel[:, :n])

    def __call__(self, mel):
        n = mel.shape[1]
        if n > self.waveform_limit and self.fallback_decoder is not None:
            return self.fallback_decoder()(mel)
        if n > self.waveform_limit:
            from inference.playback.reading_stream import blocks
            return torch.cat(list(blocks(mel, self)))[None]
        audio = self.model("waveform").predict({"mel": mel.contiguous().cpu().numpy()})["audio"]
        if audio.shape != (1, n*STEP):
            raise ValueError("Unexpected Core ML waveform length")
        return torch.from_numpy(audio)
