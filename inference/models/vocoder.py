# SPDX-License-Identifier: GPL-3.0-only
"""SpeechBrain LJSpeech HiFi-GAN inference with optional adapted layers."""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inference.audio_format import RATE, STEP

SIZE = 1024
CHECKPOINT = Path(__file__).resolve().parents[2]/"local/cori-speech/hifigan/generator.ckpt"
DIGEST = "1a389f24ffdc3769e0b9c0331f9d803ad0b78185e0da4f2d094e29eedbc11640"


def slaney():
    step = np.log(6.4)/27
    mel = np.linspace(0, 15+np.log(8)/step, 82)
    hz = np.where(mel < 15, mel*200/3, 1000*np.exp((mel-15)*step))
    freq = np.fft.rfftfreq(SIZE, 1/RATE)[:, None]
    up = (freq-hz[:-2])/np.diff(hz)[:-1]
    down = (hz[2:]-freq)/np.diff(hz)[1:]
    return torch.tensor(np.minimum(up, down).clip(0)*2/(hz[2:]-hz[:-2]), dtype=torch.float32)


def spectrum(audio):
    window = torch.hann_window(SIZE, device=audio.device)
    x = torch.stft(audio, SIZE, STEP, window=window, return_complex=True)
    return (x.abs().transpose(-1, -2) @ slaney().to(audio.device)).clamp_min(1e-5).log()


class Vocoder:
    def __init__(self, device, path=CHECKPOINT):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError("Wrong generator checkpoint")
        raw = torch.load(io.BytesIO(data), map_location=device, weights_only=True)
        self.layers = {}
        for key, v in raw.items():
            if key.endswith(".conv.weight_v"):
                name = key.removesuffix(".conv.weight_v")
                g = raw[name+".conv.weight_g"]
                weight = v*(g/v.norm(dim=(1, 2), keepdim=True))
                self.layers[name] = (weight, raw[name+".conv.bias"])

    def adapted(self, patch):
        """Share unchanged layers without mutating the cached base decoder."""
        from copy import copy
        decoder = copy(self)
        decoder.layers = self.layers.copy()
        for key, pair in patch.items():
            if key not in self.layers or len(pair) != 2:
                raise ValueError("Unexpected generator layer")
            values = []
            for value, base in zip(pair, self.layers[key], strict=True):
                if value.shape != base.shape or value.dtype != base.dtype:
                    raise ValueError(f"Incompatible generator tensor for {key}")
                values.append(value.to(base.device))
            decoder.layers[key] = tuple(values)
        return decoder

    @torch.inference_mode()
    def __call__(self, mel):
        return self.synthesize(mel)

    def synthesize(self, mel):
        """Synthesize with gradients to the input and any trainable decoder weights."""
        def conv(x, name, dilation=1):
            w, b = self.layers[name]
            return F.conv1d(x, w, b, dilation=dilation, padding=dilation*(w.size(2)//2))
        def residual(x, index):
            for j, dilation in enumerate((1, 3, 5)):
                block = f"resblocks.{index}.convs"
                z = conv(F.leaky_relu(x, .1), block+f"1.{j}", dilation)
                x = x+conv(F.leaky_relu(z, .1), block+f"2.{j}")
            return x
        x = conv(F.pad(mel.transpose(1, 2), (5, 5), mode="replicate"), "conv_pre")
        for i, stride in enumerate((8, 8, 2, 2)):
            x = F.conv_transpose1d(F.leaky_relu(x, .1), *self.layers[f"ups.{i}"],
                                   stride=stride, padding=stride//2)
            x = sum(residual(x, i*3+k) for k in range(3))/3
        return conv(F.leaky_relu(x), "conv_post").tanh()[:, 0, STEP*5:-STEP*5]
