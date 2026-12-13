#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare identical vowel joins after changing MIDI trigger placement."""

import argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.measure_join_motion import motion
from experiments.archive.measure_joins import transitions
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice


def spectral_motion(pcm, centre):
    """Maximum log-mel change and mean curvature over five windows spaced by 5 ms."""
    from experiments.archive.measure_bend_spectrum import shape

    centres = centre+np.rint(np.arange(-2,3)*.005*RATE).astype(int)
    profiles = shape(pcm, centres)
    steps = np.diff(profiles, axis=0)
    return steps.std(axis=1).max(), np.diff(steps, axis=0).std(axis=1).mean()


def observations(folder,directory,colour=False):
    bank = read_voice(directory)
    units = {u["file"]:u for u in bank["units"]}
    paths = sorted((folder/"midi").glob("*.mid")) or sorted(folder.glob("*.mid"))
    sequence,rows = {},{}
    for path in paths:
        case = path.stem.split("--")[0]
        if case in sequence:
            raise ValueError("Expected one render per passage")
        score = performance(path,bank,PRELUDE)
        sequence[case] = [note["file"] for note in score["events"]]
        stem = path.stem if "--" in path.stem else case+"--python"
        rate,pcm = wavfile.read(folder/"clips"/(stem+".wav"))
        if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
            raise ValueError("Expected mono PCM16 at 44.1 kHz")
        for index,(frame,label,kind,left,right) in transitions(score,units,indexed=True):
            if kind!="join" or min(frame,len(pcm)-frame)<.022*RATE:
                continue
            if not index or sequence[case][index-1:index+1]!=[left,right]:
                raise ValueError("Could not identify adjacent notes")
            key = case,index,label
            if key in rows:
                raise ValueError("Duplicate join")
            rows[key] = motion(pcm,frame)
            if colour and rows[key] is not None:
                rows[key] += spectral_motion(pcm, frame)
    return sequence,rows


def unchanged_pairs(runs):
    """Keep identical adjacent notes at the same ordinal in equal-length scores."""
    reference = runs[0][0]
    for sequence,_ in runs:
        if set(sequence) != set(reference) or any(
                len(sequence[k]) != len(reference[k]) for k in reference):
            raise ValueError("Expected the same note counts per passage")
    valid = {(case, i) for case, notes in reference.items() for i in range(1, len(notes))
             if all(seq[case][i-1:i+1] == notes[i-1:i+1] for seq,_ in runs)}
    return [(reference, {k:v for k,v in rows.items() if k[:2] in valid}) for _,rows in runs]


def compare(runs):
    if not runs[0][0] or any(seq!=runs[0][0] for seq,_ in runs):
        raise ValueError("Expected identical sample sequences")
    shared = set.intersection(*(set(rows) for _,rows in runs))
    paired = sorted(k for k in shared if all(rows[k] is not None for _,rows in runs))
    if not paired:
        raise ValueError("No common voiced joins")
    print("Shared joins",len(shared),"voiced in all",len(paired))
    print("p50 and p90 for maximum step and curvature in cents, then dB")
    for _,rows in runs:
        print("Voiced",sum(v is not None for v in rows.values()),"of",len(rows))
        print(np.percentile([rows[k] for k in paired],[50,90],axis=0).round(3))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",type=Path,nargs=2,action="append",required=True)
    parser.add_argument("--unchanged-pairs", action="store_true",
                        help="Compare matching adjacent notes at identical indices only")
    parser.add_argument("--colour",action="store_true",help="Append log-mel step and curvature in dB")
    args = parser.parse_args()
    if args.colour:
        print("Last two columns are mel step and curvature in dB")
    runs = [observations(*entry,colour=args.colour) for entry in args.entry]
    compare(unchanged_pairs(runs) if args.unchanged_pairs else runs)
