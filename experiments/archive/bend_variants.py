# SPDX-License-Identifier: GPL-3.0-only
"""Choose a prefiltered sample address from the scheduled MIDI pitch curve."""

from collections import defaultdict

import numpy as np

from experiments.archive.expressive_midi import HOP
from experiments.archive.performed_bends import clock, profile
from experiments.archive.phone_envelope import anchors_for, family


def weights(unit):
    """Restrict the pitch summary to the vowel portions of a sample."""
    grid = np.arange(0,unit["frames"],HOP)
    envelope = np.interp(grid,anchors_for(unit),[family(p)=="V" for p in unit["phones"]])
    if not envelope.any():
        raise ValueError("Expected at least one voiced vowel anchor")
    return envelope


def index(units):
    result = defaultdict(list)
    for unit in units:
        if "variant" not in unit:
            continue
        pos,cents = unit["variant"]
        if type(pos) is not int or not 0<=pos<len(units) or type(cents) is not int or not 0<abs(cents)<=400:
            raise ValueError("Invalid bend variant")
        base = units[pos]
        if ("variant" in base or "loop" in base or "loop" in unit or
                any(unit.get(k)!=base.get(k) for k in ("frames","storage_rate","phones","start","stop","anchors"))):
            raise ValueError("Bend variants require matching one-shot clocks")
        result[base["file"]].append((unit,cents,weights(base)))
    return result


def route(score,variants,bend_range):
    """Change paired Note On and Off keys without moving any wire event."""
    messages = score["messages"]
    wheel = []
    pending = {}
    occupied = defaultdict(list)
    pairs = {}
    attacks = []
    for i,(t,(cmd,key,v)) in enumerate(messages):
        kind = cmd&240
        if kind==224:
            wheel.append((t,key+128*v-8192))
        elif kind==144 and v:
            if key in pending:
                raise ValueError("Overlapping note on the same key")
            pending[key] = i
            attacks.append(i)
        elif kind in (128,144):
            start = pending.pop(key)
            pairs[start] = i
            occupied[key].append((start,i))
    if pending:
        raise ValueError("Unreleased note")
    timeline = clock(dict(wheel=wheel,bend_range=bend_range))
    for start,event in zip(attacks,score["events"],strict=True):
        options = variants.get(event["file"])
        if not options:
            continue
        end = pairs[start]
        t,attack = messages[start]
        if attack[1:]!=[event["key"],event["velocity"]]:
            raise ValueError("Unexpected note order during bend routing")
        curve = profile(timeline,t,event["frames"])
        w = options[0][2]
        pitch = float(curve@w/w.sum())
        unit,centre,_ = min(options,key=lambda item:abs(pitch-item[1]))
        if abs(pitch-centre)>=abs(pitch):
            continue
        key = unit["key"]
        if key!=event["key"]:
            if any(i<end and j>start for i,j in occupied[key]):
                continue
            occupied[key].append((start,end))
        messages[start] = t,[attack[0],key,unit["velocity"]]
        off,release = messages[end]
        messages[end] = off,[release[0],key,release[2]]
        event.update({k:unit[k] for k in ("file","key","velocity","selector")})
