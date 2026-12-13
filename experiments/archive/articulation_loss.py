# SPDX-License-Identifier: GPL-3.0-only
"""Word-local spectral excursions and temporal contrast for inventory search."""

from inference.frontend.text import VOWELS


def region(unit):
    labels = unit["phones"]
    if any(p in {"s","z","ʃ","ʒ","tʃ","dʒ","f","v","θ","ð","h"} for p in labels):
        return 2
    if any(p[0] in VOWELS for p in labels):
        return 1
    return 0


def components(output,target):
    """Compare distributions inside each word while retaining the order of changes."""
    import torch
    # The middle window is 25 ms. Keep the 12 probes of each word separate.
    def measures(features):
        _,bands,_,level = features
        bands = bands.reshape(-1,12,bands.shape[-1])
        level = level.reshape(-1,12)
        # Neighbouring samples share a probe to reduce sensitivity to small shifts.
        smooth = (bands[:,1:]+bands[:,:-1])*.5
        return (bands.sort(dim=1).values,
                smooth[:,2:]-smooth[:,:-2],
                level.sort(dim=1).values,
                level[:,2:]-level[:,:-2])
    return torch.stack([(a-b).abs().mean()
                        for a,b in zip(measures(output),measures(target),strict=True)])


def distance(output,target):
    shape,motion,level,envelope = components(output,target)
    return .60*shape+.15*motion+.15*level+.10*envelope
