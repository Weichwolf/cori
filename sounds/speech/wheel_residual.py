# SPDX-License-Identifier: GPL-3.0-only
"""Correct projected acoustic pitch using available wheel travel at each knot."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from bank import RATE
from sample_onsets import WHEEL_CENTER,guard_limits


def basis(expression,score,times,initial,bends,pitch):
    hop = times[1]-times[0]
    events = score["events"]
    scale = 100*expression.bend_range/WHEEL_CENTER
    limits = guard_limits(len(times),hop,events,expression.detune,expression.bend_range)
    register,gesture = expression.melody(events,times)
    valid = np.isfinite(pitch) & (abs(pitch)<850)
    projected = np.where(valid,pitch+gaussian_filter1d((bends-initial)*scale,1.25),0.)
    def blur(x,ms):
        return gaussian_filter1d(x,.001*ms*RATE/hop)
    mass = blur(valid.astype(float),42)
    centre = blur(projected,42)/np.maximum(mass,.35)
    reg = register/200
    diff = np.clip(reg-centre/200,-1.5,1.5)
    starts = np.array([events[c["first_event"]]["at"] for c in score["clauses"]])
    ends = np.array([e["at"]+e["stop"] for e in
                     [events[c["first_event"]-1] for c in score["clauses"][1:]]+[events[-1]]])
    index = np.maximum(0,np.searchsorted(starts,times,side="right")-1)
    elapsed = np.maximum(0,times-starts[index])/RATE
    left = np.maximum(0,ends[index]-times)/RATE
    entry,exit = np.exp(-elapsed/.34),np.exp(-left/.30)
    before = np.array([float(c["before"]==",") for c in score["clauses"]])[index]
    # Preserve headroom smoothly around guarded attacks, including the final reset.
    distance = distance_transform_edt(limits[1]>=WHEEL_CENTER-1)
    free = np.minimum(1,distance*hop/(.016*RATE))
    activity = blur(valid.astype(float),15)
    gate = activity*(.3+.7*free)
    x = np.column_stack([np.ones_like(reg),reg,abs(reg),diff,abs(diff),
                         gesture/100,entry,exit,entry*before,exit*reg,
                         np.exp(-elapsed/.095),np.exp(-left/.060),
                         (reg-blur(reg,130)),blur(bends*scale,35)/150])
    return x*gate[:,None],(limits-bends)*scale


def apply(features,room,weights):
    weights = np.asarray(weights,dtype=float)
    if weights.shape!=(features.shape[1],) or not np.isfinite(weights).all():
        raise ValueError("Invalid wheel residual coefficients")
    delta = 150*np.tanh(features@weights/150)
    return np.clip(delta,*room)


def smooth(change,room,weight):
    """Regularize changes between knots under the original attack constraints."""
    if not np.isfinite(weight) or weight<=0:
        raise ValueError("Expected positive smoothing weight")
    # Minimize squared deviation from the learned correction plus weight
    # times squared first differences. The difference operator has norm <= 2.
    step = 1/(1+4*weight)
    momentum = (1-np.sqrt(step))/(1+np.sqrt(step))
    previous = x = change
    for _ in range(24):
        y = x+momentum*(x-previous)
        gradient = y-change-weight*np.diff(np.pad(np.diff(y),1))
        previous,x = x,np.clip(y-step*gradient,*room)
    return x


def temper(change,base,penalties):
    """Reduce large transpositions before smoothing the residual."""
    penalty = np.asarray(penalties,float)
    if penalty.shape!=(2,) or not np.isfinite(penalty).all() or (penalty<0).any():
        raise ValueError("Expected two nonnegative bend penalties")
    target = base+change
    excess = target-np.clip(target,-100.,100.)
    weight = np.where(target<0,penalty[0],penalty[1])
    # Proximal step for a squared cost outside the central semitone.
    return change-excess*(weight/(1+weight))


def correct(expression,score,times,initial,bends,pitch,model,capture):
    """Adjust the second pass before unvoiced timing compensation."""
    features,room = basis(expression,score,times,initial,bends,pitch)
    if capture:
        capture(features,room)
    if not model:
        return
    scale = 100*expression.bend_range/WHEEL_CENTER
    change = apply(features,room,model["weights"])
    if penalties := model.get("temper"):
        change = temper(change,bends*scale,penalties)
    if weight := model.get("smooth"):
        change = smooth(change,room,weight)
    bends += np.rint(change/scale).astype(int)
