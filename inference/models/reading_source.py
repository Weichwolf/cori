# SPDX-License-Identifier: GPL-3.0-only
"""Separate pitch-synchronous and residual power in short speech windows."""

import torch

EDGES = (75, 500, 1000, 2000, 3500, 5500, 7500)


def components(windows, rate):
    """Soft harmonic mask around a shared, waveform-estimated period."""
    width = round(.04*rate)
    if windows.shape[-1] != width:
        raise ValueError("Expected 40 ms windows")
    taper = torch.hann_window(width, device=windows.device)
    x = (windows-windows.mean(-1, keepdim=True))*taper
    z = torch.fft.rfft(x, 2*width)
    power = z.abs().square()
    corr = torch.fft.irfft(power, 2*width)
    auto = torch.fft.irfft(torch.fft.rfft(taper, 2*width).abs().square(), 2*width)
    lo, hi = round(rate/420), round(rate/85)+1
    ratios = corr[...,lo:hi]/corr[...,:1].clamp_min(1e-9)*(auto[0]/auto[lo:hi])
    confidence, index = ratios.max(-1)
    lag = index+lo
    phase = lag[...,None]*(torch.arange(width+1, device=x.device)*(torch.pi/width))
    mask = (.5+.5*phase.cos())*((confidence[...,None]-.25)/.65).clamp(0, 1)
    return z, mask, confidence.clamp(0,1)


def energies(windows, rate):
    z, mask, confidence = components(windows, rate)
    power = z.abs().square()/(.375*windows.shape[-1]**2)
    tonal = power*mask
    parts = torch.stack([tonal, power-tonal], -1)
    bands = torch.stack([parts[...,round(a/12.5):round(b/12.5),:].sum(-2)
                         for a,b in zip(EDGES, EDGES[1:])], -2)
    return bands, confidence


class Balance(torch.nn.Module):
    """Predict bounded band gains in dB, sharing or separating both components."""
    def __init__(self, width, separate):
        super().__init__()
        from torch import nn
        self.net = nn.Sequential(nn.Linear(82, width), nn.SiLU(), nn.Linear(width, 12 if separate else 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mel, pitch):
        x = torch.cat(((mel+6)/3, pitch), -1)
        db = 5*self.net(x).tanh().unflatten(-1, (6,-1))
        active = ((mel.amax(-1)+5)/2).clamp(0,1)
        return db.expand(*db.shape[:-1],2)*active[...,None,None]


def render(audio, db):
    """Overlap-add spectral changes to the original signal, preserving phase."""
    import torch.nn.functional as F
    from inference.models.vocoder import RATE, STEP
    n = round(RATE*.04)
    if audio.ndim != 1 or db.shape != (len(audio)//STEP, 6, 2) or len(audio)%STEP:
        raise ValueError("Inconsistent waveform and gain clock")
    windows = F.pad(audio, (n//2,n//2)).unfold(0,n,STEP)[:-1]
    z, mask, _ = components(windows, RATE)
    # Crossfade neighbouring bands on the physical frequency axis.
    centres = db.new_tensor([(a+b)/2 for a,b in zip(EDGES, EDGES[1:])])
    hz = torch.arange(n+1, device=audio.device)*12.5
    right = torch.searchsorted(centres,hz).clamp(1,len(centres)-1)
    frac = ((hz-centres[right-1])/(centres[right]-centres[right-1])).clamp(0,1)
    gains = torch.lerp(db[:,right-1], db[:,right], frac[:,None])
    power = torch.pow(10., gains/10)
    factor = torch.lerp(power[...,1], power[...,0], mask).sqrt()
    # Fade the correction above the supervised range and below 75 Hz.
    edge = ((8000-hz)/500).clamp(0,1)*(hz/75).clamp(0,1)
    delta = torch.fft.irfft(z*((factor-1)*edge), 2*n)[:, :n]
    taper = torch.hann_window(n, device=audio.device)
    def add(x):
        y = F.fold(x.T[None], (1,len(audio)+n-STEP), (1,n), stride=(1,STEP))
        return y.flatten()[n//2:n//2+len(audio)]
    return audio+add(delta*taper)/add(taper.square().expand_as(delta)).clamp_min(.25)
