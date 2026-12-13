# SPDX-License-Identifier: GPL-3.0-only
"""Compare clause register, pitch movement and peak placement in frozen readings."""

import numpy as np


def evaluate(pitch, valid, lengths):
    """Pitch has reader, word and half axes. Use identical supported points."""
    if sum(lengths) != len(valid):
        raise ValueError("Clause word mismatch")
    rows = []
    start = 0
    for size in lengths:
        span = slice(start, start+size)
        start += size
        keep = valid[span]
        if keep.sum() < 2:
            continue
        x = pitch[:, span]
        voice = x[:, keep]
        register = voice.mean(1)
        shape = voice-register[:, None]
        row = dict(register=abs(register[1:]-register[0]),
                   centred=abs(shape[1:]-shape[0]).mean(1))
        both = keep.ravel()[1:] & keep.ravel()[:-1]
        delta = np.diff(x.reshape(len(x), -1), axis=1)[:, both]
        if delta.shape[1]:
            row["motion"] = abs(delta[1:]-delta[0]).mean(1)
            for direction, sign in (("rise", 1), ("fall", -1)):
                chosen = delta[0]*sign >= 100
                if chosen.any():
                    row[direction] = (delta[1:, chosen]*sign > 0).mean(1)
        # Highest mean voiced pitch is a proxy for prominence. Ignore near ties.
        supported = keep.any(1)
        if supported.sum() >= 3:
            words = (x*keep).sum(-1)[:, supported]/keep.sum(-1)[supported]
            if np.diff(np.sort(words[0])[-2:])[0] >= 50:
                peaks = words.argmax(1)
                row["peak"] = (peaks[1:] == peaks[0]).astype(float)
        rows.append({k: v.tolist() for k, v in row.items()})
    return rows


def report(results, names):
    print("shape models", names)
    for field in ("register", "centred", "motion", "rise", "fall", "peak"):
        chunks = [np.array([r[field] for r in rows if field in r]) for rows in results.values()]
        chunks = [c for c in chunks if len(c)]
        if not chunks:
            continue
        sums = np.stack([x.sum(0) for x in chunks])
        counts = np.array(list(map(len, chunks)))
        ids = np.random.default_rng(681).integers(len(chunks), size=(5000, len(chunks)))
        samples = sums[ids].sum(1)/counts[ids].sum(1)[:, None]
        bounds = np.percentile(samples-samples[:, :1], [2.5, 97.5], axis=0)
        print(field, counts.sum(), np.concatenate(chunks).mean(0).round(4),
              "95% vs first", bounds.round(4))
