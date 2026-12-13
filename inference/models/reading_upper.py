# SPDX-License-Identifier: GPL-3.0-only
"""Learn upper-register mel corrections while preserving ordinary pitch conditioning."""

import torch
from torch import nn
from torch.nn import functional as F

from inference.models.vocoder import slaney, RATE, SIZE


class Upper(nn.Module):
    def __init__(self, harmonic, width):
        super().__init__()
        self.harmonic = harmonic
        if harmonic:
            bank = slaney()
            freq = torch.arange(len(bank))*RATE/SIZE
            self.register_buffer("centres", (bank.T@freq)/bank.sum(0))
            inputs, outputs = 11, 1
        else:
            self.register_buffer("centres", torch.linspace(380, 620, 25))
            inputs, outputs = 105, 80
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, mel, hz):
        z = (mel+6)/3
        if not self.harmonic:
            bands = torch.exp(-.5*((hz-self.centres)/18).square())
            return torch.cat([z, 4*bands], -1)
        near = F.pad(z, (2, 2), mode="replicate").unfold(-1, 5, 1)
        rank = (self.centres/hz).round().clamp_min(1)
        distance = (self.centres-rank*hz)/hz
        context = [distance, distance.abs(), torch.exp(-40*distance.square()),
                   self.centres.expand_as(z)/3000, ((hz-400)/100).expand_as(z),
                   z.mean(-1, keepdim=True).expand_as(z)]
        return torch.cat([near, torch.stack(context, -1)], -1)

    def forward(self, mel, pitch, voice):
        hz = 194*torch.exp(pitch[..., None]/5)
        gain = ((hz-398)/28).clamp(0, 1)*voice[..., None].sigmoid()
        features = self.features(mel, hz.clamp(390, 600))
        delta = self.net(features).reshape_as(mel)
        return mel+gain*delta.clamp(-6, 6)


@torch.inference_mode()
def project(net, frames, text, inside, config):
    """Set the upper vowel quantile of explicit calls from the available text."""
    import numpy as np
    from inference.models.reading_modes import layout, alternatives, encode, Register, GROUPS
    units = layout(text, inside)
    pairs = []
    for i, src, ref in alternatives(units):
        if any(a != b and a in GROUPS[2] for a, b in zip(src[1], ref[1], strict=True)):
            pairs.append((i, src))
    if not pairs:
        return frames
    device = next(net.parameters()).device
    x = encode([src for _, src in pairs], device).cpu()
    size = config["inputs"]
    with torch.random.fork_rng(devices=[]):
        model = Register(size, 64, 6).eval()
    predictions = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        predictions.append(model(x[:, :size]))
    estimates = torch.stack(predictions).mean(0).reshape(-1, 3, 2)
    hz = 220*2**(estimates[:, config["quantile"], 1]/4)
    f = torch.as_tensor(frames, device=device)[None]
    pitch, voice = net(f, torch.ones(f.shape[:2], dtype=torch.bool, device=device), pitch_only=True)
    pitch = pitch[0].cpu().numpy()
    vowel = np.isin(frames[:, 2], config["vowels"]) & (voice[0].cpu().numpy() > 0)
    first = (frames[:, -1] < -1+2/(7*np.exp(frames[:, -2]))) & (frames[:, 7] == 1)
    ids = first.cumsum()-1
    shift = np.zeros(len(ids), np.float32)
    for (i, _), target in zip(pairs, hz.tolist(), strict=True):
        a, b = units[i][:2]
        turn = (ids >= a) & (ids < b) & (frames[:, 2] != config["silence"])
        support = turn & vowel
        if support.sum() >= 3:
            delta = 5*np.log(target/194)-np.percentile(pitch[support], 90)
            shift[turn] = np.clip(delta, 0, 5*np.log(2))
    smooth = np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    frames[:, -3] += np.minimum(smooth, np.maximum(5*np.log(550/194)-pitch, 0))
    return frames
