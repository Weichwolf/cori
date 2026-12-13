# SPDX-License-Identifier: GPL-3.0-only
"""Write normalized mono PCM files."""

import numpy as np
from scipy.io import wavfile


SR = 16000


HOP = 160


def write_pcm(wave, dest, rate=SR):
    if not np.isfinite(wave).all():
        raise ValueError("Invalid synthesis result")
    peak = max(abs(wave).max(), .01)
    wavfile.write(dest, rate, np.rint(wave*(30000/peak)).astype("<i2"))
