# SPDX-License-Identifier: GPL-3.0-only
"""Infer the pitch of a quoted turn relative to nearby narration."""

import numpy as np
import torch

from inference.models.reading_modes import Register, describe, encode, layout


def anchors(units):
    """Prefer a preceding narrator turn in the same paragraph."""
    for i, unit in enumerate(units):
        if not unit[2][0] or (unit[1]-unit[0] == 1 and not any(unit[2][1:5])):
            continue
        if i > 0 and not unit[4] and not units[i-1][2][0]:
            yield i, i-1
        elif i+1 < len(units) and not unit[5] and not units[i+1][2][0]:
            yield i, i+1


def targets(values, config):
    if config["quantiles"]:
        return values.reshape(-1, 3, 2)
    return values[:, None]


def turn_shift(pitch, anchor, supported, low, high, blend):
    """Adjust both register and range, limiting changes to stable commands."""
    if supported.sum() < 4 or len(anchor) < 4:
        return np.zeros_like(pitch)
    median, peak = np.percentile(pitch[supported], [50, 90])
    reference = np.median(anchor)
    wanted_base = reference+low
    wanted_peak = max(wanted_base, reference+high)
    ratio = np.clip((wanted_peak-wanted_base)/max(.2, peak-median), .65, 1.6)
    return np.clip(blend*((wanted_base-median)+(pitch-median)*(ratio-1)), -1.2, 1.5)


@torch.inference_mode()
def project(net, frames, text, inside, config):
    units = layout(text, inside)
    pairs = list(anchors(units))
    if not pairs:
        return frames
    device = next(net.parameters()).device
    source = [describe(units, i) for i, _ in pairs]
    if config["inputs"] > 24:
        features = encode(source, device).cpu()
    else:
        features = torch.tensor([r[0] for r in source], dtype=torch.float32)
    direction = torch.tensor([[float(n < i)] for i, n in pairs])
    x = torch.cat([direction, features], 1)[:, :config["inputs"]]
    with torch.random.fork_rng(devices=[]):
        model = Register(config["inputs"], 64, 6 if config["quantiles"] else 2).eval()
    estimates = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        estimates.append(targets(model(x), config))
    y = torch.stack(estimates).mean(0).numpy()*(5*np.log(2)/4)
    f = torch.as_tensor(frames, device=device)[None]
    pitch, voice = net(f, torch.ones(f.shape[:2], dtype=torch.bool, device=device), pitch_only=True)
    pitch = pitch[0].cpu().numpy()
    vowel = np.isin(frames[:, 2], config["vowels"]) & (voice[0].cpu().numpy() > 0)
    first = (frames[:, -1] < -1+2/(7*np.exp(frames[:, -2]))) & (frames[:, 7] == 1)
    ids = first.cumsum()-1
    shift = np.zeros(len(ids), np.float32)
    for (i, neighbour), curves in zip(pairs, y, strict=True):
        a, b = units[i][:2]
        l, r = units[neighbour][:2]
        turn = (ids >= a) & (ids < b) & (frames[:, 2] != config["silence"])
        anchor = (ids >= l) & (ids < r) & vowel
        low, high = curves[len(curves)//2]
        blend = config["blend"]
        if config["quantiles"]:
            # Use the ensemble interval width as a measure of directional uncertainty.
            spread = np.maximum(0, curves[-1]-curves[0]).mean()
            blend /= max(1., spread/.8)
        shift[turn] = turn_shift(pitch[turn], pitch[anchor], vowel[turn], low, high, blend)
    smooth = np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    frames[:, -3] += np.clip(smooth, -1.2, np.maximum(5*np.log(540/194)-pitch, 0))
    return frames
