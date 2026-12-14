# SPDX-License-Identifier: GPL-3.0-only
"""Optional Vocos inference for Cori's center-aligned 8 kHz mel features."""

from copy import copy, deepcopy
import hashlib
from pathlib import Path
import sys

import torch

from inference.models.vocoder import RATE, SIZE, STEP

ASSETS = Path(__file__).resolve().parents[2]/"local/vocoder-alternatives"
WEIGHTS = "0af7b6f4b153819ada44a917135acf33944cdbb70cde0701eda3d100153799c7"
INPUT_LIMIT = 1.5


class MelInputAdapter(torch.nn.Module):
    """Bounded correction on the vocoder's native log-Mel clock."""

    context = 4

    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv1d(80, width, 5, padding=2), torch.nn.SiLU(),
            torch.nn.Conv1d(width, width, 5, padding=2), torch.nn.SiLU(),
            torch.nn.Conv1d(width, 80, 1),
        )
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)

    def forward(self, mel):
        delta = self.layers((mel+6).transpose(1, 2)).transpose(1, 2)
        speech = ((mel.amax(-1, keepdim=True)+8.)*.5).clamp(0, 1)
        return mel+INPUT_LIMIT*speech*delta.tanh()


def move_centres(mel):
    """Interpolate the frame-zero convention onto half-hop-centred frames."""
    return (mel+torch.cat([mel[:, 1:], mel[:, -1:]], dim=1))*.5


class VocosDecoder:
    # The embedding and eight blocks span 27 frames in either direction.
    # Allow additional frames for interpolation and the overlap-add window.
    context = 32

    def __init__(self, device, assets=ASSETS):
        code = assets/"minimal"
        model = assets/"vocos"
        config = model/"config.yaml"
        weights = model/"pytorch_model.bin"
        if not all(p.is_file() for p in (code/"minimal_vocoders/vocos.py", config, weights)):
            raise ValueError(f"Vocos assets are missing under {assets}. "
                             "See experiments/reports/neural-vocoder-alternatives.md.")
        if str(code) not in sys.path:
            sys.path.append(str(code))
        from minimal_vocoders.common import read_yaml
        from minimal_vocoders.vocos import Vocos

        cfg = Vocos.parse_config(read_yaml(config))
        if (cfg["sampling_rate"], cfg["hop_size"], cfg["num_mels"], cfg["n_fft"],
                cfg["fmin"], cfg["fmax"], cfg["mel_scale"], cfg["center"], cfg["head_center"],
                cfg["num_layers"]) != (RATE, STEP, 80, SIZE, 0, 8000, "slaney", False, False, 8):
            raise ValueError("Unexpected Vocos feature format or receptive field")
        with weights.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS:
                raise ValueError(f"Unexpected checkpoint at {weights}")
            handle.seek(0)
            state = torch.load(handle, weights_only=True, map_location="cpu")
        network = Vocos(cfg)
        network.load_state_dict(network.convert_state_dict(state))
        self.network = network.to(device).eval()
        self.input_adapter = None

    def adapted(self, weights, tail=None):
        """Load a fitted synthesis projection and optional final two backbone blocks."""
        decoder = deepcopy(self)
        decoder.network.out.load_state_dict(weights)
        if tail is not None:
            decoder.network.convnext[-2:].load_state_dict(tail)
        return decoder

    def corrected(self, config):
        """Share the vocoder weights and add a checkpoint's input adapter."""
        decoder = copy(self)
        device = next(self.network.parameters()).device
        adapter = MelInputAdapter(config["width"])
        adapter.load_state_dict(config["weights"])
        decoder.input_adapter = adapter.to(device).eval()
        decoder.context = type(self).context+adapter.context
        return decoder

    @torch.inference_mode()
    def native(self, mel):
        """Decode features already measured at the decoder's frame centers."""
        if self.input_adapter is not None:
            mel = self.input_adapter(mel)
        audio = self.network(mel.transpose(1, 2))
        if audio.shape != (mel.shape[0], mel.shape[1]*STEP):
            raise ValueError("Unexpected Vocos sample count")
        return audio

    def __call__(self, mel):
        return self.native(move_centres(mel))
