# SPDX-License-Identifier: GPL-3.0-only
"""Plan a smooth path through BP12 cutoff, resonance and parallel mix."""

from functools import lru_cache

import numpy as np
from scipy.signal import freqz

from experiments.archive.bank import CHANNEL
from experiments.archive.phone_envelope import SIZE, WINDOW, FILTERS
from experiments.archive.speech_filter import coefficients


@lru_cache(maxsize=4)
def states(depth):
    # Include the dry path at every setting so the filter can move in gaps.
    controls = []
    responses = []
    for cutoff in range(64, 109, 4):
        for resonance in (18, 38):
            b, a = coefficients(cutoff, resonance)
            if np.max(abs(np.roots(a))) >= 1:
                raise ValueError("Unstable BP12 candidate")
            _, h = freqz(b, a, worN=np.linspace(0, np.pi, SIZE//2+1))
            for mix in (0, depth//2, depth):
                controls.append((cutoff, resonance, mix))
                responses.append(abs(1+(h-1)*mix/128)**2)
    controls = np.asarray(controls)
    # Discourage moving an audible resonance. Relax the penalty when dry.
    delta = controls[:, None, :] - controls[None, :, :]
    wet = controls[:, 2]/depth
    exposure = np.maximum(wet[:, None], wet[None, :])
    retune = (delta[:, :, 0]/4)**2 + (delta[:, :, 1]/20)**2
    cost = (.02+1.5*exposure)*retune + 1.5*(delta[:, :, 2]/depth)**2
    return controls, np.asarray(responses), cost


def path(grid, selected, frames, target, depth):
    controls, response, cost = states(depth)
    power = abs(np.fft.rfft(frames*WINDOW)/(32768*SIZE/2))**2
    errors = np.zeros((len(grid), len(controls)))
    # Evaluate the phase-sensitive dry/wet transfer before mel integration.
    for i, transfer in enumerate(response):
        bands = 10*np.log10((power*transfer) @ FILTERS.T + 1e-9)
        errors[selected, i] = np.var(bands-target, axis=1)
    errors += .25*(controls[:, 2]/depth)**2
    silent = np.ones(len(grid), dtype=bool)
    silent[selected] = False
    silent[[0, -1]] = True
    errors[np.ix_(silent, controls[:, 2] != 0)] = np.inf

    previous = errors[0]
    links = np.zeros(errors.shape, dtype=np.int16)
    cols = np.arange(len(controls))
    for i in range(1, len(grid)):
        trial = previous[:, None] + cost
        links[i] = trial.argmin(axis=0)
        previous = errors[i] + trial[links[i], cols]
    best = np.empty(len(grid), dtype=int)
    best[-1] = previous.argmin()
    for i in range(len(grid)-1, 0, -1):
        best[i-1] = links[i, best[i]]
    return controls[best], errors


def messages(grid, selected, frames, target, depth, settings):
    previous = (*settings, 0)
    curve, _ = path(grid, selected, frames, target, depth)
    # Restore the patch between streaming blocks.
    curve[-1] = previous
    for t, values in zip(grid, curve, strict=True):
        for cc, old, value in zip((80, 81, 53), previous, values, strict=True):
            if old != value:
                yield int(t), [0xb0 | CHANNEL, cc, int(value)]
        previous = values


def held_messages(grid, selected, frames, target, depth, settings):
    """Keep filter coefficients fixed until the input and tail have faded."""
    curve, errors = path(grid, selected, frames, target, depth)
    indices = np.flatnonzero(curve[:, 2])
    if not len(indices):
        return
    # At a 10 ms hop, three dry steps allow the 5 ms balance ramp to finish
    # and a further 25 ms for the resonator to decay before retuning.
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 3)+1)
    # Holding the mix fixed makes its regularization equal for all settings.
    controls = states(depth)[0]
    losses = errors[indices].reshape(len(indices), -1, 3)
    mix = np.where(curve[indices, 2] == depth, 2, 1)
    costs = losses[np.arange(len(indices)), :, mix].T
    previous = tuple(settings)
    first = 0
    for run in runs:
        end = first+len(run)
        best = costs[:, first:end].sum(axis=1).argmin()
        first = end
        current = tuple(controls[3*best, :2])
        for cc, old, value in zip((80, 81), previous, current, strict=True):
            if old != value:
                yield int(grid[run[0]]), [0xb0 | CHANNEL, cc, int(value)]
        previous = current
        level = 0
        for i in range(run[0], run[-1]+2):
            if level != curve[i, 2]:
                level = int(curve[i, 2])
                yield int(grid[i]), [0xb0 | CHANNEL, 53, level]
    reset = int(grid[indices[-1]] + 4*(grid[1]-grid[0]))
    for cc, old, value in zip((80, 81), previous, settings, strict=True):
        if old != value:
            yield reset, [0xb0 | CHANNEL, cc, int(value)]
