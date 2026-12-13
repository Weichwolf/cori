# SPDX-License-Identifier: GPL-3.0-only
"""Suppress a repeated stop release across unrelated sample edges using CC2."""

import numpy as np

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.breath import NEUTRAL, apply_control

STEP = round(.005*RATE)
CC = 0xb0|CHANNEL


def gesture(levels,reference,merged):
    """Inspect eight 5 ms bins on either side of a stop anchor."""
    left = int(np.argmax(levels[1:8]))+1
    right = int(np.argmax(levels[8:15]))+8
    a,b = levels[left],levels[right]
    if min(a,b)<reference-13 or abs(a-b)>12:
        return
    if right-left>=4 and min(levels[left+1:right])<min(a,b)-10:
        trough = left+1+int(np.argmin(levels[left+1:right]))
        # Attenuate the early burst and restore before the intended release.
        return max(0,left-2),trough,9.
    if merged and max(a,b)>reference+2:
        return max(0,left-2),min(16,right+3),min(6.,max(a,b)-reference)


def overlay(messages,spans):
    """Scale the existing expression curve for each half-open interval."""
    if not spans:
        return messages
    base = {}
    other = []
    for t,m in messages:
        if m[0]==CC and m[1]==2:
            base[t] = m[2]
        else:
            other.append((t,m))
    times = set(base)
    for a,b,_ in spans:
        times.update((a,b))
    value = previous = NEUTRAL
    for t in sorted(times):
        value = base.get(t,value)
        depth = max((db for a,b,db in spans if a<=t<b),default=0.)
        new = round(value*10**(-depth/20))
        if new!=previous or t in base:
            other.append((t,[CC,2,new]))
            previous = new
    return sorted(other,key=lambda item:item[0])


def shape(score,preview,frame,mode):
    if preview is None or mode not in ("split","both","slots"):
        raise ValueError("Expected breath preview and stop join mode")
    controls = [(t,m[2]) for t,m in score["messages"] if m[0]==CC and m[1]==2]
    x = np.diff(apply_control(preview,controls).astype(float))
    if len(x)<16*STEP:
        return
    power = np.r_[0.,np.cumsum(x*x)]
    def level(points):
        return 10*np.log10(1+np.diff(power[points])/STEP)
    reference = np.percentile(level(np.arange(0,len(power),STEP)),95)
    spans = []
    for left,right in zip(score["events"],score["events"][1:]):
        label = left["phones"][-1]
        if label not in ("p","t","k") or right["phones"][0]!=label:
            continue
        a,b = left["source_join"],right["source_join"]
        if a[0]==b[0] and a[2]==b[1]:
            continue
        end = frame(left["at"]+left["stop"])
        start = frame(right["at"]+right["centre"])
        mid = (start+end)//2
        if abs(start-end)>2*STEP or mid<8*STEP or mid+8*STEP>=len(power):
            continue
        levels = level(mid+np.arange(-8,9)*STEP)
        change = gesture(levels,reference,mode!="split")
        if change:
            first,last,depth = change
            begin = mid-8*STEP
            spans.append((begin+first*STEP,begin+last*STEP,depth))
    if mode=="slots":
        score["stop_spans"] = spans
    else:
        score["messages"] = overlay(score["messages"],spans)


def scheduled(messages,spans):
    """Keep every scheduled tick, fitting extra CC2 boundaries between events."""
    from experiments.archive.midi_speech import DIN_FRAMES
    if not spans:
        return messages
    result = []
    value = previous = NEUTRAL
    boundaries = sorted({t for a,b,_ in spans for t in (a,b)})
    index = free = 0

    def level(t):
        depth = max((db for a,b,db in spans if a<=t<b),default=0.)
        return round(value*10**(-depth/20))

    for t,msg in [*messages,(float("inf"),None)]:
        while index<len(boundaries):
            at = max(free,boundaries[index])
            if at+DIN_FRAMES>t:
                break
            while index<len(boundaries) and boundaries[index]<=at:
                index += 1
            new = level(at)
            if new!=previous:
                result.append((at,[CC,2,new]))
                previous = new
                free = at+DIN_FRAMES
        if msg is not None:
            if msg[0]==CC and msg[1]==2:
                value = msg[2]
                previous = level(t)
                msg = [CC,2,previous]
            result.append((t,msg))
            free = t+DIN_FRAMES
    return result
