# SPDX-License-Identifier: GPL-3.0-only
"""Build context windows and expand phonemes onto the acoustic clock."""

import numpy as np


def context(labels, onset, vocab):
    ids = np.array([vocab.get(p, 0) for p in labels])
    edge = np.asarray(onset)
    def nearby(x):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x, 2), 5)
    return np.concatenate([nearby(ids), nearby(edge)], axis=1)


def expand(features, counts):
    idx = np.repeat(np.arange(len(counts)), counts)
    duration = counts[idx]
    frac = (np.arange(len(idx))+.5-np.repeat(counts.cumsum()-counts, counts))/duration
    return np.column_stack([features[idx], np.log(duration/7), frac*2-1]).astype(np.float32)
