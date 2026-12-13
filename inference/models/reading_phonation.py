# SPDX-License-Identifier: GPL-3.0-only
"""Estimate a spectral change for a decrease in periodicity on voiced frames."""

import torch
from torch import nn


class Phonation(nn.Module):
    def __init__(self, width, bins):
        super().__init__()
        self.front = nn.Linear(82, width)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, bins*2))
        self.bins = bins
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, mel, pitch):
        x = torch.cat(((mel+6)/3, pitch), -1)
        y = self.out(self.front(x)).float()
        if self.bins != 80:
            y = torch.nn.functional.interpolate(y.reshape(-1, 2, self.bins), size=80,
                                                 mode="linear", align_corners=True)
            y = y.reshape(*x.shape[:-1], 160)
        return (3*y.tanh()).chunk(2, -1)


def indicated(text):
    """Apply a whisper cue to the preceding quoted speech, never to its tag."""
    from inference.frontend.text import WORD, chunks
    from inference.models.reading_dialogue import quoted
    flags, _ = quoted(text)
    words = WORD.findall(chunks(text))
    if len(words) != len(flags):
        raise ValueError("Inconsistent word count")
    cue = [False]*len(words)
    for i in range(1, len(words)):
        if flags[i] or not flags[i-1]:
            continue
        tail = []
        for j in range(i, min(len(words), i+4)):
            if flags[j]:
                break
            tail.append(words[j])
        if not any(w in ("whispered", "whispering") for w in tail):
            continue
        j = i-1
        while j >= 0 and flags[j]:
            cue[j] = True
            j -= 1
    return cue


def change(mel, pitch, models, mask, amount):
    """Only use the spectral slope learned from reduced periodicity."""
    delta = torch.stack([m(mel, pitch)[1] for m in models]).mean(0)
    confidence = ((pitch[..., 1]-.4)/.5).clamp(0, 1)
    gain = confidence*mask
    gain = torch.nn.functional.avg_pool1d(gain[:, None], 5, 1, 2)[:, 0]*mask
    return mel+amount*gain[..., None]*delta


class Aspiration(nn.Module):
    """Neural aperiodic excitation conditioned on the reader's predicted spectra."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.scale = nn.Sequential(nn.Linear(80, width), nn.SiLU(), nn.Linear(width, width))
        self.wave = nn.ConvTranspose1d(width, 1, 1024, stride=256, padding=384, bias=False)

    def forward(self, mel, noise):
        gains = self.scale((mel+6)/3).clamp(-7, 5).exp()
        return .01*self.wave((gains*noise).transpose(1,2))[:, 0]


def aspirate(model, text, mel, pitch, mask, audio, amount):
    """Blend independent neural excitation on voiced regions of indicated words."""
    import hashlib
    import torch.nn.functional as F
    from inference.models.vocoder import STEP
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    noise = torch.randn(*mel.shape[:2], model.width,
                        generator=torch.Generator().manual_seed(seed)).to(mel.device)
    air = model(mel, noise)
    def rms(x):
        power = x.reshape(*mask.shape, STEP).square().mean(-1)
        return F.avg_pool1d(power[:,None], 7, 1, 3).clamp_min(1e-8).sqrt()
    def expand(x):
        return F.interpolate(x, scale_factor=STEP, mode="linear", align_corners=False)[:,0]
    ratio = (rms(audio)/rms(air)).clamp(max=8)
    voicing = ((pitch[...,1]-.35)/.55).clamp(0,1)
    weight = F.avg_pool1d((mask*voicing)[:,None], 5, 1, 2)*mask[:,None]
    mix = expand(weight)*amount
    return (1-.72*mix)*audio+.55*mix*expand(ratio)*air
