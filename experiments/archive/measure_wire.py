#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Stress the speech-channel timing under serial MIDI transmission."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.archive.book_cases import early_releases
from experiments.archive.midi_speech import play_notes, read_tracks
from experiments.archive.speech import PRELUDE, RATE, read_voice

# One status and two data bytes, each with start and stop bits.
MESSAGE_SECONDS = 30/31250


def queued(events, division):
    """Account for waiting time, removing the common one-message latency."""
    free = 0.
    for tick,command,key,value in events:
        at = tick/(2*division)
        start = max(at,free)
        free = start+MESSAGE_SECONDS
        frame = max(0,round((start-PRELUDE)*RATE))
        yield frame,(command,key,value),(start-at)*1000


def controller_load(events, division, lanes, hz, stagger):
    """Reserve serial slots for hypothetical CC curves during playback."""
    if not 1 <= lanes <= 128 or hz <= 0 or lanes*hz > 2*division:
        raise ValueError("Invalid controller count or update frequency")
    start = round(PRELUDE*2*division)
    end = events[-1][0]
    added = []
    for i in range(lanes):
        step = 0
        while True:
            tick = start+round((step+(i/lanes if stagger else 0))*2*division/hz)
            if tick >= end:
                break
            added.append((tick,None,i,step%128))
            step += 1
    # Give actual performance messages priority at equal ticks.
    return sorted([*events,*added],key=lambda event:event[0])


def measure(bank, files, lanes=0, hz=50, stagger=False):
    units = {u["file"]:u for u in bank["units"]}
    attacks,delays,busy,short = [],[],[],[]
    for path in files:
        division,events = read_tracks(path,allow_pitch_wheel=True)
        if not events:
            raise ValueError("Expected channel events")
        if lanes:
            events = controller_load(events,division,lanes,hz,stagger)
        received = []
        for frame,message,ms in queued(events,division):
            delays.append(ms)
            if message[0] is None:
                continue
            command,_,value = message
            if command&240==144 and value:
                attacks.append(ms)
            received.append((frame,message))
        score = play_notes(received,bank)
        short.extend(dict(midi=path.name,**row) for row in early_releases(score,units))
        busy.append(len(events)*MESSAGE_SECONDS/(frame/RATE+MESSAGE_SECONDS))
    if not attacks:
        raise ValueError("Expected speech notes")

    def stats(values):
        p95,p99,peak = np.percentile(values,[95,99,100]).round(4)
        return dict(count=len(values),p95_ms=p95,p99_ms=p99,max_ms=peak,
                    above_half_ms=sum(v>.5 for v in values))

    return dict(messages=stats(delays),attacks=stats(attacks),early_releases=short,
                max_passage_utilization=round(max(busy),4))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("files",type=Path,nargs="+")
    parser.add_argument("--lanes",type=int,default=0,help="Simulated extra CC streams")
    parser.add_argument("--hz",type=int,default=50,help="Updates per second per extra stream")
    parser.add_argument("--stagger",action="store_true",help="Space CC updates evenly")
    args = parser.parse_args()
    print(json.dumps(measure(read_voice(args.bank),args.files,args.lanes,args.hz,args.stagger),indent=2))
