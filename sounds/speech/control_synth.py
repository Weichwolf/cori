# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic source/filter instruments. No text, learned weights or recordings."""

import math

import torch
import torch.nn.functional as F

SR = 16000
HOP = 160
FFT = 640
BANDS = 32
TABLES = 16
PERIOD = 128
KINDS = ("pulse", "minimum", "glottal", "wavetable")


def scale(freq, bands=BANDS):
    """Linear interpolation of log gains on a mel-spaced filter bank."""
    pos = torch.log1p(freq/700)*(bands-1)/math.log1p(SR/1400)
    return (1-(pos[:, None]-torch.arange(bands, device=freq.device)).abs()).clamp_min(0)


def transfer(log_gain, minimum):
    if not minimum:
        return log_gain.exp()
    # Double positive quefrencies to reconstruct the causal phase.
    cep = torch.fft.irfft(log_gain)
    k = torch.arange(FFT, device=cep.device)
    lift = (k <= FFT//2).float() + ((k > 0) & (k < FFT//2)).float()
    return torch.fft.rfft(cep*lift).exp()


def excite(f0, glottal, tables=None, weights=None):
    """Unit-power pulse train. Bound phase gradients to one control interval."""
    hz = F.interpolate(f0[:, None], scale_factor=HOP, mode="linear",
                       align_corners=False).squeeze(1)
    inc = (hz/SR).unflatten(1, (-1, HOP))
    cycles = inc.cumsum(-1)
    total = cycles[..., -1].detach().double()
    phase = ((total.cumsum(1)-total).remainder(1).float()[..., None]+cycles).flatten(1)
    if tables is not None:
        # Interpolate the table index in time and the sample address in phase.
        curves = weights @ tables
        t = (torch.arange(phase.size(1), device=phase.device)+.5)/HOP-.5
        t = t.clamp(0, curves.size(1)-1)
        pos = phase.remainder(1)*PERIOD
        k = pos.long()%PERIOD
        def lookup(frame):
            offset = frame[None, :]*PERIOD
            bank = curves.flatten(1)
            return torch.lerp(bank.gather(1, offset+k), bank.gather(1, offset+(k+1)%PERIOD),
                              pos-pos.floor())
        return torch.lerp(lookup(t.long()), lookup(t.ceil().long()), t-t.floor())
    d = phase-phase.round()
    if glottal:
        # Periodic Poisson kernel with two time constants and DC removed.
        # A narrow closure followed by a slower return of glottal flow.
        def kernel(t, width):
            a = torch.exp((-2*math.pi*width/SR)*hz)
            return (1-a.square())/((1-a).square()+4*a*torch.sin(math.pi*t).square())
        return (kernel(d, .85)-kernel(d-.12, 3.5))*torch.sqrt(2*math.pi*hz/SR)
    step = hz/SR
    return ((1-d.abs()/step).clamp_min(0)-step)*torch.sqrt(1.5/step)


class Synth:
    """Controls per 10 ms are Hz and two sets of 32 natural-log amplitude gains."""

    def __init__(self, kind, device, tables=None):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        if (tables is not None) != (kind == "wavetable"):
            raise ValueError("Wavetable playback needs a shared bank")
        self.tables = tables
        freq = torch.fft.rfftfreq(FFT, 1/SR, device=device)
        self.weights = scale(freq).T.contiguous()
        self.window = torch.hann_window(FFT, device=device)
        self.cut = ((freq-65)/70).clamp(0, 1)

    def __call__(self, controls, noise=None):
        batch, length, channels = controls.shape
        extra = TABLES if self.tables is not None else 0
        if channels != 1+2*BANDS+extra:
            raise ValueError("Expected F0 and two filter envelopes")
        tone = excite(controls[..., 0], self.kind == "glottal", self.tables,
                      controls[..., 1+2*BANDS:])
        if noise is None:
            generator = torch.Generator(device=tone.device).manual_seed(320)
            noise = torch.randn(tone.shape, generator=generator, device=tone.device)
        source = torch.stack((tone, noise), dim=2).transpose(1, 2)
        pad = (FFT-HOP)//2
        frames = F.pad(source, (pad, pad)).unfold(-1, FFT, HOP).transpose(1, 2)
        gains = controls[..., 1:1+2*BANDS].reshape(batch, length, 2, BANDS) @ self.weights
        response = transfer(gains, self.kind != "pulse")
        spectrum = torch.fft.rfft(frames*self.window)
        result = torch.fft.irfft((spectrum*response).sum(2)*self.cut)
        # Four overlapping Hann windows have a squared sum of 1.5.
        block = (result*(self.window/1.5)).transpose(1, 2)
        wave = F.fold(block, (1, length*HOP+2*pad), (1, FFT), stride=(1, HOP))
        return wave[:, 0, 0, pad:-pad]


@torch.inference_mode()
def render_pcm(kind, controls, tables, dest):
    write_pcm(Synth(kind, "cpu", tables)(controls)[0].numpy(), dest)


def write_pcm(wave, dest, rate=SR):
    import numpy as np
    from scipy.io import wavfile
    if not np.isfinite(wave).all():
        raise ValueError("Invalid synthesis result")
    peak = max(abs(wave).max(), .01)
    wavfile.write(dest, rate, np.rint(wave*(30000/peak)).astype("<i2"))


if __name__ == "__main__":
    import argparse
    import numpy as np
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Replay controls with no text or neural model")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.bundle) as bundle:
        tables = torch.from_numpy(bundle["tables"]) if bundle["tables"].size else None
        render_pcm(str(bundle["kind"]), torch.from_numpy(bundle["controls"]), tables, args.output)
