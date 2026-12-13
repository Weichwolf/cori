# SPDX-License-Identifier: GPL-3.0-only
"""Correct word duration through wheel changes in unvoiced intervals."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE
from experiments.archive.intonation import PHASE_ONE, increment
from experiments.archive.sample_onsets import WHEEL_CENTER, guard_limits


def mark_words(sequence,words,targets):
    """Place text timing targets on source offsets after nucleus insertion."""
    boundaries = {0:0}
    for first,last,_ in words:
        boundaries[last] = sum(targets[first:last+1])
    index = 0
    for unit,fallback,pitch in sequence:
        cuts = []
        if fallback:
            if unit["phones"][0]==SILENCE:
                index += 1
            elif index in boundaries:
                cuts.append((unit["stop"],boundaries[index]))
        elif not unit.get("nucleus"):
            start = unit["start"]
            anchors = [start,*[start+a for a in unit.get("anchors",())],unit["stop"]]
            if len(anchors)!=len(unit["phones"]):
                raise ValueError("Expected a centre for every recorded phone")
            for a,b in zip(anchors,anchors[1:]):
                if index in boundaries:
                    fraction = targets[index]/(targets[index]+targets[index+1])
                    cuts.append((round(a+fraction*(b-a)),boundaries[index]))
                index += 1
        yield (dict(unit,word_cuts=cuts) if cuts else unit),fallback,pitch
    if index!=len(targets)-1:
        raise ValueError("Timing plan differs from selected phones")


def trim_gates(sequence,words,targets,margin_ms):
    """Shorten excess vowel holds only within the remaining whole-word budget."""
    if not np.isfinite(margin_ms) or margin_ms<0:
        raise ValueError("Expected nonnegative word timing margin")
    result = list(sequence)
    clock = 0
    start = None
    pending = []
    annotated = ((u,f,None) for u,f in sequence)
    for i,(unit,_,_) in enumerate(mark_words(annotated,words,targets)):
        origin = clock-unit["start"]
        if unit.get("gate_reduction"):
            pending.append(i)
        for offset,goal in unit.get("word_cuts",()):
            end = origin+offset
            if goal and pending:
                if start is None:
                    raise ValueError("Missing word onset")
                available = max(0,end-start-goal-round(margin_ms*.001*RATE))
                for index in pending:
                    held,fallback = result[index]
                    trim = min(available,held["gate_reduction"])
                    available -= trim
                    result[index] = dict(held,stop=held["stop"]-trim,frames=held["frames"]-trim),fallback
            pending.clear()
            start = end
        clock = origin+unit["stop"]
    return result


def intervals(events):
    start = None
    for event in events:
        for offset,goal in event.get("word_cuts",()):
            stop = event["at"]+offset
            if goal:
                if start is None or stop<=start:
                    raise ValueError("Expected increasing word boundaries")
                yield start,stop,goal
            start = stop


def correct(bends,pitch,events,hop,detune,bend_range,depth,high=None,centre=False):
    """Use the provisional render to protect voiced periods and attack zones."""
    if not 0<depth<=1 or len(pitch)!=len(bends):
        raise ValueError("Expected aligned pitch and wheel data and depth in (0,1]")
    if not np.isfinite(pitch).any():
        return
    distance = distance_transform_edt(~np.isfinite(pitch))*hop/RATE
    freedom = np.clip((distance-.008)/.012,0,1)
    if high is not None:
        # Taper timing control as the upper band rises from -48 to -32 dBFS.
        if np.shape(high)!=pitch.shape or not np.isfinite(high).all():
            raise ValueError("Expected one finite upper band level per wheel sample")
        protection = gaussian_filter1d(np.clip((high-42)/16,0,1),.006*RATE/hop)
        if centre:
            bends[:] = np.rint(bends*(1-protection*freedom)).astype(int)
        freedom *= 1-protection
    limits = guard_limits(len(bends),hop,events,detune,bend_range)
    clock = np.arange(len(bends))*hop
    rates = np.array([increment(int(v)*bend_range/WHEEL_CENTER) for v in bends])/PHASE_ONE
    elapsed = np.r_[0,np.cumsum(hop/rates[:-1])]
    offsets = np.zeros(len(bends))
    for a,b,goal in intervals(events):
        i,j = np.searchsorted(clock,[a,b])
        room = hop*freedom[i:j].sum()
        if room<.012*RATE:
            continue
        duration = np.interp(b,clock,elapsed)-np.interp(a,clock,elapsed)
        error = duration-goal
        excess = np.sign(error)*max(0.,abs(error)-.012*RATE)
        # Invert the local pitch-to-rate slope at unity. Limit the excursion
        # even if the entire consonant cannot absorb the duration error.
        steps = np.clip(12/np.log(2)*excess/room,-bend_range,bend_range)
        offsets[i:j] = depth*steps*WHEEL_CENTER/bend_range
    change = gaussian_filter1d(offsets,.007*RATE/hop)*freedom
    bends[:] = np.rint(np.clip(bends+change,*limits)).astype(int)


def sustain_words(score,times,bends,bend_range,limit_ms,*,final_only=True):
    """Recover time lost to sample selection and bends in whole loop periods."""
    if not 0<limit_ms<=80:
        raise ValueError("Expected a sustain limit in (0,80] ms")
    rates = np.array([increment(int(v)*bend_range/WHEEL_CENTER) for v in bends[:-1]])/PHASE_ONE
    clock = np.r_[0,np.cumsum(np.diff(times)/rates)]
    events = score["events"]
    starts = [c["first_event"] for c in score["clauses"]]+[len(events)]
    holds = {}
    for lo,hi in zip(starts,starts[1:]):
        words = list(intervals(events[lo:hi]))
        for a,b,goal in (words[-1:] if final_only else words):
            span = np.interp(b,times,clock)-np.interp(a,times,clock)
            missing = min(goal-span,limit_ms*.001*RATE)
            if missing<=0:
                continue
            for i in range(hi-1,lo-1,-1):
                e = events[i]
                if "loop" not in e or e.get("word_cuts"):
                    continue
                first,last = e["loop"]
                end = e["at"]+e["gate"]
                if e["gate"]<last or not a<=e["at"]+first<end<=b:
                    continue
                period = last-first
                cost = np.interp(end,times,clock)-np.interp(end-period,times,clock)
                count = min(round(missing/cost),int(limit_ms*.001*RATE/cost))
                if "max_gate" in e:
                    count = min(count,max(0,(e["max_gate"]-e["gate"])//period))
                if count:
                    holds[i] = count*period
                break
    if not holds:
        return
    # A vowel gesture may start on the preceding sample. Shift all local
    # control points through the same piecewise linear score clock.
    knots = [0]
    mapped = [0]
    shift = 0
    for i in sorted(holds):
        e = events[i]
        a,b = e["at"]+e["centre"],e["at"]+e["stop"]
        knots.extend((a,b))
        mapped.extend((a+shift,b+shift+holds[i]))
        shift += holds[i]
    knots.append(score["frames"])
    mapped.append(score["frames"]+shift)
    score["advance"] += shift
    score["frames"] += shift
    shift = 0
    for i,e in enumerate(events):
        origin = e["at"]
        def local(t):
            return np.interp(origin+t,knots,mapped)-origin-shift
        if "pitch_shape" in e:
            x,y = e["pitch_shape"]
            e["pitch_shape"] = [local(np.asarray(x)).tolist(),y]
        if "energy_targets" in e:
            e["energy_targets"] = [(local(t),v) for t,v in e["energy_targets"]]
        if "direction_targets" in e:
            e["direction_targets"] = [(local(a),local(b),v) for a,b,v in e["direction_targets"]]
        if "accent_targets" in e:
            e["accent_targets"] = [[(local(t),p,v) for t,p,v in group] for group in e["accent_targets"]]
        e["at"] += shift
        if i in holds:
            for key in ("frames","stop","gate"):
                e[key] += holds[i]
            shift += holds[i]
