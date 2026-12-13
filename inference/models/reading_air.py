# SPDX-License-Identifier: GPL-3.0-only
"""Train a stochastic waveform decoder for sustained pauses in Cori's readings."""

import hashlib

import torch
from torch import nn
import torch.nn.functional as F

from inference.models.vocoder import STEP, SIZE


class Air(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.scale = nn.Sequential(nn.Linear(80, width), nn.SiLU(), nn.Linear(width, width),
                                   nn.Softplus())
        self.wave = nn.ConvTranspose1d(width, 1, SIZE, stride=STEP, padding=(SIZE-STEP)//2, bias=False)

    def forward(self, mel, noise):
        gain = self.scale((mel+9)/2)
        return self.wave((gain*noise).transpose(1, 2))[:, 0]*.0002


def envelope(x, mel):
    """Keep stop releases, short gaps and voiced edges on the speech path."""
    duration = 7*x[..., -2].exp()
    distance = .5*duration*(1-x[..., -1].abs())
    quiet = ((-4.5-mel.amax(-1))/1.5).clamp(0, 1)
    weight = ((distance-5)/4).clamp(0, 1)*quiet
    weight = weight*((x[..., 2] == 1) & (duration >= 24-.01))
    return F.interpolate(weight[:, None], scale_factor=STEP, mode="linear", align_corners=False)[:, 0]


class Texture(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.air = net.air
        self.inhale = getattr(net, "inhale", None)
        self.mix = getattr(net, "inhale_mix", None)

    def forward(self, x, mel, noise):
        source = mel
        if self.inhale is not None:
            from inference.models.reading_inhale import condition
            source = condition(self.inhale, x, mel, self.mix)
        return self.air(source.clamp(-11.51, -4), noise)


@torch.inference_mode()
def texture(net, text, x, mel):
    from inference.backends.reading_graphs import exported, run
    if not (exported() or hasattr(net, "air")):
        return None
    # Identical noise for full and chunked playback without touching global RNG.
    seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")
    width = net.air_width if exported() else net.air.wave.in_channels
    noise = torch.randn(*mel.shape[:2], width,
                        generator=torch.Generator().manual_seed(seed))
    x = x.to(mel.device)
    samples = run("breath", lambda: Texture(net), x, mel, noise.to(mel.device))
    return samples, envelope(x, mel)


def blend(audio, layer, offset=0):
    if layer is None:
        return audio
    samples, weight = layer
    region = slice(offset, offset+audio.size(-1))
    return torch.lerp(audio, samples[..., region], weight[..., region])
