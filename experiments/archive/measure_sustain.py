#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pair sustained vowel exits by source context and score bend and voice motion."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.expressive_midi import sampled_pitch
from experiments.archive.measure_periods import probe
from experiments.archive.measure_join_motion import motion
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice


def collect(folder, directory, variant, all_voiced=False):
    bank = read_voice(directory)
    units = {u["file"]:u for u in bank["units"]}
    result = {}
    for wav in sorted((folder/"clips").glob(f"*--{variant}.wav")):
        case = wav.stem.split("--")[0]
        midi = folder/"midi"/(wav.stem+".mid")
        rate,pcm = wavfile.read(wav)
        if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
            raise ValueError("Expected mono PCM16 at 44.1 kHz")
        score = performance(midi if midi.exists() else folder/(case+".mid"),bank,PRELUDE)
        times,values = np.array([(0,0),*score["wheel"]]).T
        events = score["events"]
        counts = Counter()
        for i,(held,right) in enumerate(zip(events,events[1:])):
            unit = units[held["file"]]
            if all_voiced:
                if not unit["pitch_end"] or not units[right["file"]]["pitch_start"]:
                    continue
                key = case,held["file"],unit["phones"][-1],right["file"]
            else:
                if not i or not unit.get("nucleus") or "gate" not in held:
                    continue
                key = case,events[i-1]["file"],unit["phones"][0],right["file"]
            counts[key] += 1
            at = right["at"]
            points = at+np.rint(np.arange(-20,21)*RATE/1000).astype(int)
            wheel = values[np.searchsorted(times,points,side="right")-1]*score["bend_range"]*100/8192
            if points[0]<0 or points[-1]>=len(pcm):
                continue
            pitch = sampled_pitch(pcm,points[::5])
            quality = probe(pcm,at)
            # The incoming attack is a fixed MIDI landmark independent of
            # the word aligner. Exclude incomplete 24 ms analysis windows.
            margin = round(.022*RATE)
            movement = motion(pcm,at) if margin<=at<len(pcm)-margin else None
            result[(*key,counts[key])] = dict(
                file=held["file"],time=at/RATE,wheel=float(np.ptp(wheel)),
                wheel_step=float(np.abs(np.diff(wheel)).max()),
                pitch=float(1200*np.log2(pitch.max()/pitch.min())) if np.all(pitch) else None,
                periodicity=quality[0] if quality else None,
                step_cents=movement[0] if movement else None,
                turn_cents=movement[1] if movement else None,
                level_step_db=movement[2] if movement else None)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",action="append",nargs=3,required=True)
    parser.add_argument("--csv",type=Path)
    parser.add_argument("--all-voiced",action="store_true",
                        help="Pair every voiced join by outgoing and incoming sample")
    args = parser.parse_args()
    studies = [collect(Path(run),Path(directory),variant,args.all_voiced) for run,directory,variant in args.entry]
    keys = sorted(set.intersection(*(set(s) for s in studies)))
    if not keys:
        raise ValueError("No matching transitions")
    print("matched",len(keys),"of",*[len(s) for s in studies])
    for group in (keys,[k for k in keys if len({s[k]["file"] for s in studies})>1]):
        for metric in ("wheel","wheel_step","pitch","periodicity","step_cents","turn_cents","level_step_db"):
            rows = [[s[k][metric] for s in studies] for k in group]
            valid = [row for row in rows if None not in row]
            if valid:
                print(metric,len(valid),np.round(np.mean(valid,axis=0),3))
    # Report the sensitivity of the result to octave tracking failures.
    # This screen never changes the main paired comparison above.
    stable = [key for key in keys if all(study[key]["step_cents"] is not None
                                        and study[key]["step_cents"] < 300 for study in studies)]
    if stable:
        for metric in ("step_cents","turn_cents"):
            data = np.asarray([[study[key][metric] for study in studies] for key in stable])
            print(metric,"below 300 cents",len(stable),"median and p90",
                  np.percentile(data,[50,90],axis=0).round(2).tolist(),
                  "smaller than baseline",(data<data[:,[0]]).sum(axis=0).tolist())
    if args.csv:
        with args.csv.open("x",newline="") as stream:
            writer = csv.writer(stream)
            fields = list(studies[0][keys[0]])
            writer.writerow(["case","left","phone","right","occurrence",
                             *(Path(d).name+"_"+f for _,d,_ in args.entry for f in fields)])
            for k in keys:
                writer.writerow([*k,*(s[k][f] for s in studies for f in fields)])
