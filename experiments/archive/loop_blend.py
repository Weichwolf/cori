#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare each sustain loop for a continuous return to its rising crossing."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, write_sample
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import valid_cut
from experiments.archive.intonation import TAPS
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import pcm_file, read_voice
from experiments.archive.vowel_loop import loop_fields


def blend(signal, loop):
    """Approach the return point along the recorded lead-in to the loop."""
    x = np.asarray(signal,dtype="<i2")
    a,b = loop
    loop_fields(a,b,len(x))
    if not (x[a-1]<=0<x[a] and b<len(x) and x[b-1]<=0<x[b]):
        raise ValueError("Expected two rising loop crossings")
    # Keep the complete interpolator neighbourhood of the return intact.
    # Blend only within the final 1.5 ms, leaving both sample fades alone.
    width = min(round(.0015*RATE),a,b-a-TAPS)
    if width<2*TAPS:
        raise ValueError("Insufficient loop history for interpolation")
    weight = np.ones(width)
    weight[:-TAPS] = .5-.5*np.cos(np.linspace(0,np.pi,width-TAPS))
    y = x.copy()
    y[b-width:b] = np.rint(x[b-width:b]*(1-weight)+x[a-width:a]*weight)
    return y


def build(source, output):
    data = read_voice(source)
    audit_bank(source,data,RESERVED)
    output.mkdir()
    (output/"units").mkdir()
    for name in ('bank.json',"phrase-model.json","pronunciation.dict","prosody.json","stress.dict"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    count = 0
    for unit in data["units"]:
        file = unit["file"]
        if "loop" not in unit:
            shutil.copyfile(source/file,output/file)
            continue
        if unit.get("storage_rate",RATE)!=RATE:
            raise ValueError("Expected full-rate loop")
        samples = blend(pcm_file(source,file),unit["loop"])
        if not valid_cut(samples):
            raise ValueError(f"Invalid cut for {file}")
        write_sample(output/file,samples.tobytes(),unit["key"])
        count += 1
    print(count,audit_bank(output,read_voice(output),RESERVED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    build(args.source,args.output)
