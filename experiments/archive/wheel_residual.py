# SPDX-License-Identifier: GPL-3.0-only
"""Correct projected acoustic pitch using available wheel travel at each knot."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from experiments.archive.bank import RATE
from experiments.archive.sample_onsets import WHEEL_CENTER, guard_limits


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
    if "steady" in model:
        base = bends*scale
        change = steady(pitch,initial*scale,base+change,base+room,model["steady"],
                        model.get("glide_limit"),model.get("anchor",0),
                        model.get("attack_only",False))-base
    bends += np.rint(change/scale).astype(int)


def steady(pitch,initial,desired,limits,weight,limit=None,anchor=0,attack_only=False):
    """Reduce local pitch reversals after register correction, in cents."""
    from experiments.archive.pitch_feedback import glide_steps, wheel_adjoint, wheel_response
    if type(weight) not in (int,float) or not np.isfinite(weight) or not 0<weight<=100:
        raise ValueError("Expected reversal weight in (0,100]")
    if limit is not None and (type(limit) not in (int,float) or not np.isfinite(limit) or limit<5):
        raise ValueError("Expected glide limit of at least five cents")
    if type(anchor) not in (int,float) or not np.isfinite(anchor) or not 0<=anchor<=100:
        raise ValueError("Expected anchor weight in [0,100]")
    if type(attack_only) is not bool:
        raise ValueError("Expected boolean attack restriction")
    lag = 3  # 12 ms at the compiler's 4 ms spacing
    if len(pitch)<=lag:
        return np.clip(desired,*limits)

    linked = np.isfinite(np.diff(pitch)) & (abs(np.diff(pitch))<180)
    valid = linked[2:] & linked[1:-1] & linked[:-2]
    if attack_only:
        # Only intervene near guarded attacks with evidence of a turn in
        # the projected trajectory. Ignore the final reset.
        guarded = limits[1]<50.
        guarded[-1] = False
        near = distance_transform_edt(~guarded)<=4 if guarded.any() else guarded
        valid &= near[1:-2] | near[2:-1]
    projected = pitch+wheel_response(desired-initial)
    slopes = glide_steps(projected,linked,1.)
    glide = slopes[:-2]+slopes[1:-1]+slopes[2:]
    # Tolerate five cents of opposing motion or jitter around a flat target.
    floor = np.where(glide>-5,-5.,-np.inf)
    ceiling = np.where(glide<5,5.,np.inf)
    if limit is not None:
        floor = np.maximum(floor,1.5*glide.clip(max=0)-limit)
        ceiling = np.minimum(ceiling,1.5*glide.clip(min=0)+limit)
    delta = np.where(valid,projected[lag:]-projected[:-lag],0.)
    if attack_only:
        error = np.where(valid,delta-np.clip(delta,floor,ceiling),0.)
        if not (abs(error)>20).any():
            return np.clip(desired,*limits)
        valid &= distance_transform_edt(abs(error)<=20)<=4
    # The two differences have norm at most two. The wheel response and
    # Gaussian averaging are contractions. Use a fixed Lipschitz bound.
    rate = 1/(1+4*weight+4+anchor)
    momentum = (1-np.sqrt(rate))/(1+np.sqrt(rate))
    previous = x = np.zeros_like(desired,dtype=float)
    room = limits-desired
    for _ in range(30):
        y = x+momentum*(x-previous)
        change = wheel_response(y)
        step = delta+change[lag:]-change[:-lag]
        error = np.where(valid,step-np.clip(step,floor,ceiling),0.)
        grad = wheel_adjoint(np.pad(error,(lag,0))-np.pad(error,(0,lag)))
        gradient = y+weight*grad-np.diff(np.pad(np.diff(y),1))
        if anchor:
            mean = gaussian_filter1d(y,4.,mode="constant")
            gradient += anchor*gaussian_filter1d(mean,4.,mode="constant")
        previous,x = x,np.clip(y-rate*gradient,*room)
    return desired+x
