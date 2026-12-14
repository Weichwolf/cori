# SPDX-License-Identifier: GPL-3.0-only
"""A conditional Vocos head for stochastic energy in voiced speech."""

import hashlib

import torch
from torch import nn

from inference.models.vocoder import SIZE, STEP


class Excitation(nn.Module):
    """Predict gain and a diffuse component in bands of sixteen FFT bins."""

    def __init__(self, width, mode):
        super().__init__()
        if mode not in {"gain", "noise", "joint"}:
            raise ValueError("Unknown excitation mode")
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(512, width), nn.SiLU(), nn.Linear(width, 64))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def ratio(self, hidden):
        return .5*torch.sigmoid(self.net(hidden)[..., 32:]-2)

    def forward(self, hidden, spec, noise):
        if spec.shape != noise.shape or spec.shape[-1] != SIZE//2+1:
            raise ValueError("Expected one noise coefficient per Fourier bin")
        gain, mix = self.net(hidden).chunk(2, -1)
        bands = spec[..., :-1].unflatten(-1, (32, 16))
        if self.mode != "gain":
            rms = bands.abs().square().mean(-1, keepdim=True).sqrt()
            ratio = .5*torch.sigmoid(mix[..., None]-2)
            diffuse = noise[..., :-1].unflatten(-1, (32, 16))*rms
            bands = (1-ratio.square()).sqrt()*bands+ratio*diffuse
        if self.mode != "noise":
            bands = bands*(.35*gain.tanh()).exp()[..., None]
        return torch.cat((bands.flatten(-2), spec[..., -1:]), -1)


def coefficients(net, hidden):
    logmag, phase = net.out(hidden).chunk(2, -1)
    return torch.polar(logmag.exp().clamp(max=100), phase)


def synthesize(spec, window):
    from minimal_vocoders.vocos import istft_same
    return istft_same(spec.transpose(1, 2), SIZE, STEP, window)


def excitation_noise(text, shape, device):
    seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8, person=b"excitation").digest(), "little")
    return torch.randn(*shape, SIZE//2+1, dtype=torch.complex64,
                       generator=torch.Generator().manual_seed(seed)).to(device)


class ExcitedDecoder:
    """Keep the same excitation samples through overlapping decoder blocks."""

    def __init__(self, decoder, config, text, mel):
        if getattr(decoder, "input_adapter", True) is not None:
            raise ValueError("Excitation requires a Vocos reader without Mel correction")
        self.context = decoder.context
        self.decoder = decoder.network
        self.model = Excitation(config["width"], config["mode"])
        self.model.load_state_dict(config["weights"])
        self.model.to(mel.device).eval()
        self.noise = excitation_noise(text, mel.shape[:2], mel.device)

    @torch.inference_mode()
    def decode_at(self, mel, start):
        from inference.models.vocos_decoder import move_centres
        hidden = self.decoder.backbone(move_centres(mel).transpose(1, 2))
        spec = coefficients(self.decoder, hidden)
        adjusted = self.model(hidden, spec, self.noise[:, start:start+mel.shape[1]])
        return synthesize(adjusted, self.decoder.window)

    def __call__(self, mel):
        return self.decode_at(mel, 0)
