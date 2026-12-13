# SPDX-License-Identifier: GPL-3.0-only
"""Choose neighboring Note On times jointly on the scheduled MIDI clock."""

import numpy as np
from scipy.fft import rfft,irfft

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS
from experiments.archive.intonation import PHASE_ONE, interpolate, wheel_phase
from experiments.archive.midi_speech import DIN_FRAMES, play_notes
from experiments.archive.vowel_loop import LEAD, extend, release

STRIDE = 4


def cycle_cost(signal,period):
    """Prefer a stable cycle length and periodic amplitude across the overlap."""
    # Five overlapping 22 ms windows separated by 4 ms.
    width = round(.022*RATE/STRIDE)
    hop = round(.004*RATE/STRIDE)
    x = np.lib.stride_tricks.sliding_window_view(signal,width,axis=-1)[:,::hop,:][:,:5,:]
    x = x-x.mean(axis=-1,keepdims=True)
    sums = np.pad(np.cumsum(x*x,axis=-1),((0,0),(0,0),(1,0)))
    lags = np.arange(round(.78*period),round(1.27*period)+1)
    corr = irfft(abs(rfft(x,n=384))**2,axis=-1)[...,lags]
    corr *= 2/(1+sums[...,[-1]]-sums[...,lags]+sums[...,-lags-1])
    peak = np.argmax(corr[...,1:-1],axis=2)+1
    a,b,c = np.moveaxis(np.take_along_axis(corr,peak[...,None]+[-1,0,1],axis=2),2,0)
    lag = lags[peak]+np.clip(.5*(c-a)/np.maximum(1e-10,2*b-a-c),-.5,.5)
    cents = 1200*np.log2(lag/period)
    steps = np.diff(cents,axis=1)
    level = 10*np.log10(1+sums[..., -1]/width)
    return (np.minimum((np.diff(steps,axis=1)/18)**2,12).mean(axis=1)
            +.35*np.minimum((steps/25)**2,12).mean(axis=1)
            +20*(1-b).mean(axis=1)+np.mean(np.diff(level,axis=1)**2,axis=1))


def segment(note,clock,points,offsets,load):
    samples = load(note["file"])
    at = note["at"]
    position = clock[points]-clock[at+offsets,None]
    if "loop" in note:
        samples = extend(samples,note["loop"],max(len(samples),int(position.max()//PHASE_ONE)+5))
    result = np.zeros(position.shape)
    valid = (position>=0)&(position<len(samples)*PHASE_ONE)&(points<at+note["frames"])
    result[valid] = interpolate(samples,position[valid])
    if "loop" in note:
        elapsed = points-at-note["gate"]
        result *= np.where(elapsed<0,1.,np.take(release(),elapsed,mode="clip"))
    return result


def choices(messages,index,note,clock,unit,radius):
    t = messages[index][0]
    lo,hi = max(-radius,-t),radius
    if index:
        prev,data = messages[index-1]
        slack = t-prev-DIN_FRAMES
        lo = max(lo,-(slack//2 if data[0]&240==144 and data[2] else slack))
    if index+1<len(messages):
        nxt,data = messages[index+1]
        slack = nxt-t-DIN_FRAMES
        hi = min(hi,slack//2 if data[0]&240==144 and data[2] else slack)
    if not lo<=0<=hi:
        raise ValueError("Expected serially scheduled messages")
    offsets = np.unique(np.rint(np.linspace(-radius,radius,9)).astype(int))
    offsets = offsets[(offsets>=lo)&(offsets<=hi)]
    if "loop" not in note:
        length = unit["frames"]*note.get("storage_rate",RATE)//RATE
        keep = clock[t+note["frames"]]-clock[t+offsets]>=length*PHASE_ONE
        offsets = offsets[keep|(offsets==0)]
    return offsets


def path(unary,edges):
    """Find a minimum-cost path through the note offset alternatives."""
    costs = unary[0]
    back = []
    for penalty,transition in zip(unary[1:],edges,strict=True):
        table = costs[:,None]+transition
        back.append(table.argmin(axis=0))
        costs = penalty+table.min(axis=0)
    route = [int(costs.argmin())]
    for previous in reversed(back):
        route.append(int(previous[route[-1]]))
    return route[::-1]


def transient(samples,rate):
    """Keep sharp attacks and frication on their original interpolation phase."""
    edge = np.abs(np.diff(np.asarray(samples,dtype=float),2))
    if not len(edge):
        return False
    context = round(.002*rate)
    guard = round(.0004*rate)
    pad = context+guard
    power = np.r_[0.,np.cumsum(np.pad(edge**2,pad))]
    i = np.flatnonzero(edge>300)
    before = power[i+context]-power[i]
    after = power[i+2*pad]-power[i+2*pad-context]
    return bool(np.any(context*edge[i]**2>64*np.maximum(before,after)))


def refine(messages,bank,load,radius):
    if not isinstance(radius,int) or not 1<=radius<=48:
        raise ValueError("Expected a radius between 1 and 48 frames")
    notes = play_notes(messages,bank)
    events = notes["events"]
    units = {u["file"]:u for u in bank["units"]}
    clocks = {rate:wheel_phase(notes,rate) for rate in {u.get("storage_rate",RATE) for u in events}}
    ids = [i for i,(_,m) in enumerate(messages) if m[0]&240==144 and m[2]]
    protected = {}
    offsets = []
    edges = []
    points = np.arange(-210,210)*STRIDE
    for j,(index,note) in enumerate(zip(ids,events,strict=True)):
        unit = units[note["file"]]
        clock = clocks[note.get("storage_rate",RATE)]
        shifts = choices(messages,index,note,clock,unit,radius)
        if bank.get("phrase_model",{}).get("phase_protect"):
            if note["file"] not in protected:
                protected[note["file"]] = transient(load(note["file"]),note.get("storage_rate",RATE))
            if protected[note["file"]]:
                shifts = np.array([0])
        offsets.append(shifts)
        if not j:
            continue
        previous = events[j-1]
        left = units[previous["file"]]
        edges.append(np.zeros((len(offsets[-2]),len(shifts))))
        if len(shifts)==len(offsets[-2])==1:
            continue
        label = unit["phones"][0]
        if label[0] not in VOWELS or label!=left["phones"][-1]:
            continue
        if left["track"]==unit["track"] and left["source_stop"]==unit["source_start"]:
            continue
        if min(left["pitch_end"],unit["pitch_start"])<=0:
            continue
        prior = clocks[previous.get("storage_rate",RATE)]
        def arrive(x,event,mark):
            return np.searchsorted(x,x[event["at"]]+mark*PHASE_ONE*event.get("storage_rate",RATE)//RATE)
        stop = (previous["at"]+previous["gate"]+LEAD if "loop" in previous
                else arrive(prior,previous,left["stop"]))
        start = arrive(clock,note,unit["start"])
        centre = (start+stop)//2
        t = centre+points
        if abs(stop-start)>.004*RATE or t[0]<previous["at"] or t[-1]>=note["at"]+note.get("gate",note["frames"]):
            continue
        speed = (clock[centre+1]-clock[centre])/PHASE_ONE*RATE/note.get("storage_rate",RATE)
        hz = speed*.5*(left["pitch_end"]+unit["pitch_start"])
        if not 120<=hz<=370:
            continue
        a = segment(previous,prior,t,offsets[-2],load)
        b = segment(note,clock,t,shifts,load)
        mixed = (a[:,None,:]+b[None,:,:]).reshape(-1,len(points))
        edges[-1] = cycle_cost(mixed,RATE/(STRIDE*hz)).reshape(len(a),len(b))
    selected = path([.75*(x/radius)**2 for x in offsets],edges)
    for i,x,k in zip(ids,offsets,selected,strict=True):
        t,m = messages[i]
        messages[i] = t+int(x[k]),m
