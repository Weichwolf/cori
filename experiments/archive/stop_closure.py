# SPDX-License-Identifier: GPL-3.0-only
"""Allow a brief quiet closure before stop releases using MIDI note timing."""

import numpy as np

from experiments.archive.bank import RATE


PAIRS = {"b":"p","p":"b","d":"t","t":"d","ɡ":"k","k":"ɡ"}


def closure_options(inventory,penalty,*,other_places=False):
    """Keep the intended release while borrowing a quiet preceding closure."""
    if not np.isfinite(penalty) or penalty<=0:
        raise ValueError("Expected a positive closure penalty")
    result = dict(inventory)
    for labels,units in inventory.items():
        stop = labels[-1]
        if len(labels)<3 or stop not in PAIRS:
            continue
        for unit in units:
            if unit["level_end"]>-35 or unit["pitch_end"]:
                continue
            for target in PAIRS if other_places else (PAIRS[stop],):
                if target==stop:
                    continue
                key = (*labels[:-1],target)
                extra = 0 if target==PAIRS[stop] else 1.5
                option = dict(unit,phones=list(key),recorded_stop=stop,closure_cost=penalty+extra)
                result[key] = [*result.get(key,()),option]
    return result


def quiet_frames(samples,limit):
    """Measure consecutive quiet 2 ms intervals starting at a join anchor."""
    width = round(.002*RATE)
    data = np.asarray(samples[:limit],dtype=float)
    count = len(data)//width
    levels = (data[:count*width].reshape(count,width)**2).mean(axis=1)
    loud = np.flatnonzero(levels>700**2)
    return (int(loud[0]) if len(loud) else count)*width


def separate(score,directory,ms):
    from experiments.archive.speech import event_pcm

    if not 0<ms<=20:
        raise ValueError("Expected at most 20 ms of extra stop closure")
    limit = round(.030*RATE)
    cap = round(ms*.001*RATE)
    cache = {}
    delay = 0
    events = score["events"]
    for before,after in zip(events,events[1:]):
        after["at"] += delay
        label = before["phones"][-1]
        if label not in ("p","t","k","b","d","ɡ") or label!=after["phones"][0]:
            continue
        a,b = before["source_join"],after["source_join"]
        if a[0]==b[0] and a[2]==b[1]:
            continue
        start = after["at"]+after["centre"]
        end = before["at"]+before["stop"]
        if abs(start-end)>.004*RATE:
            continue
        left = event_pcm(directory,before,cache)[:before["stop"]]
        right = event_pcm(directory,after,cache)[after["centre"]:]
        prior = quiet_frames(left[::-1],limit)
        following = quiet_frames(right,limit)
        if min(prior,following)<round(.002*RATE):
            continue
        extra = min(cap,max(0,limit-prior-following-(start-end)))
        delay += extra
        after["at"] += extra
    score["frames"] += delay
    score["advance"] += delay
