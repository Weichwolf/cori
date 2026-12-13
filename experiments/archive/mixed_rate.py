# SPDX-License-Identifier: GPL-3.0-only
"""Store selected one-shot regions at half rate while retaining output-frame anchors."""

import numpy as np
from scipy.signal import resample_poly

from experiments.archive.bank import RATE, sample_bytes
from experiments.archive.build_bank import valid_cut, zero_crossings
from experiments.archive.intonation import header_pitch

STORAGE_RATE = RATE//2
MARGIN = round(.0034*STORAGE_RATE)


def pack(unit, samples):
    """Return updated metadata and PCM, or None if the original must be retained."""
    if "loop" in unit or unit.get("storage_rate",RATE)!=RATE:
        return None
    try:
        header_pitch(unit["key"],STORAGE_RATE)
    except ValueError:
        return None
    source = np.asarray(samples,dtype=float)
    if len(source)!=unit["frames"]:
        raise ValueError("Unexpected input length")
    reduced = np.rint(resample_poly(source,1,2)).clip(-32768,32767).astype("<i2")
    starts = zero_crossings(reduced,0,min(unit["start"]//2-2,MARGIN),0,True)
    ends = zero_crossings(reduced,max(unit["stop"]//2+2,len(reduced)-MARGIN),
                          len(reduced)-2,len(reduced)-1,False)
    if not starts or not ends:
        return None
    first,last = int(starts[0]),int(ends[0])
    pcm = reduced[first:last+1].copy()
    pcm[0] = pcm[-1] = 0
    if not valid_cut(pcm):
        return None
    # Internal anchors are relative to the first phone centre.
    packed = dict(unit,storage_rate=STORAGE_RATE,frames=len(pcm)*2,
                  start=unit["start"]-2*first, stop=unit["stop"]-2*first,
                  storage_bytes=sample_bytes(len(pcm)))
    return packed,pcm
