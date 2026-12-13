#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Text features for a small model that predicts timing and pitch for MIDI."""

from hashlib import blake2s
import math

from inference.frontend.text import SILENCE, VOWELS

FEATURE_BUCKETS = 896


def feature_index(*parts):
    data = "\0".join(str(part) for part in parts).encode()
    return int.from_bytes(blake2s(data,digest_size=4).digest(),"little") % FEATURE_BUCKETS


def phone_features(word, position, count, phones, previous, following):
    left = (SILENCE,SILENCE,*previous)[-2:]
    right = (*following,SILENCE,SILENCE)[:2]
    padded = left+tuple(phones)+right
    location = "first" if position==0 else "last" if position+1==count else "middle"
    vowel = 0
    for index,label in enumerate(phones):
        left2,left,_,right,right2 = padded[index:index+5]
        internal = "initial" if index==0 else "final" if index+1==len(phones) else "inner"
        yield (
            feature_index("phone",label),
            feature_index("left",left,label),
            feature_index("right",label,right),
            feature_index("window",left2,left,label,right,right2),
            feature_index("word",word,label),
            feature_index("phone-position",label,internal),
            feature_index("clause",label,location),
            feature_index("vowel-count",label,vowel,min(6,len(phones))),
        )
        vowel += label[0] in VOWELS


class MidiProsody:
    def __init__(self, model):
        import numpy as np

        with np.load(model,allow_pickle=False) as data:
            self.features = data["features"].astype(np.float32)*float(data["scale"])
            self.output = data["output"].astype(np.float32)
            self.bias = data["bias"].astype(np.float32)
            self.training_tracks = set(data["training_tracks"].tolist())

    def adjust(self, word, position, count, phones, previous, following, durations, pitches):
        import numpy as np

        tokens = list(phone_features(word,position,count,phones,previous,following))
        embedded = self.features[tokens].mean(axis=1)
        offsets = np.tanh(embedded) @ self.output + self.bias
        return (
            [max(1,round(value*math.exp(float(np.clip(offset,-.45,.45)))))
             for value,offset in zip(durations,offsets[:,0],strict=True)],
            [value*2**float(np.clip(offset,-.30,.30))
             for value,offset in zip(pitches,offsets[:,1],strict=True)],
        )
