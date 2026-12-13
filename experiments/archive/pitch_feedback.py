# SPDX-License-Identifier: GPL-3.0-only
"""Measure a provisional MIDI mix and reduce short pitch deviations."""


import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import RATE

def contour(pcm,centres,*,brightness=False):
    """Normalized autocorrelation near each centre, with parabolic lag refinement."""
    half = round(.012*RATE)
    idx = np.asarray(centres)[:,None]+np.arange(-half,half)
    x = pcm[idx.clip(0,len(pcm)-1)].astype(float)
    x -= x.mean(1,keepdims=True)
    power = np.pad(np.cumsum(x*x,axis=1),((0,0),(1,0)))
    lag = np.arange(RATE//390,RATE//110)
    spectrum = abs(np.fft.rfft(x,n=2048))**2
    corr = np.fft.irfft(spectrum)[:,lag]
    corr *= 2/(power[:,[-1]]-power[:,lag]+power[:,-lag-1]+1)
    peaks = (corr[:,1:-1]>corr[:,:-2]) & (corr[:,1:-1]>=corr[:,2:])
    possible = peaks & (corr[:,1:-1]>=np.maximum(.60,.93*corr.max(axis=1,keepdims=True)))
    k = possible.argmax(axis=1)+1
    left,middle,right = corr[np.arange(len(x))[:,None],k[:,None]+[-1,0,1]].T
    shift = .5*(right-left)/np.maximum(1e-8,2*middle-left-right)
    level = 10*np.log10(power[:,-1]/x.shape[1]+1)
    valid = possible.any(1) & (level>40)
    pitch = RATE/(lag[k]+np.clip(shift,-.5,.5))
    result = np.where(valid,1200*np.log2(pitch/214),np.nan),level
    if brightness:
        # Reuse the autocorrelation spectrum. Parseval scaling gives mean
        # square PCM amplitude in the upper consonant band.
        lo,hi = (round(hz*2048/RATE) for hz in (3000,10000))
        high = 2*spectrum[:,lo:hi].sum(axis=1)/(2048*x.shape[1])
        return *result,10*np.log10(high+1)
    return result


def residual(pitch,sigma):
    """Remove local curvature while preserving linear glides and unvoiced gaps."""
    values = np.zeros(len(pitch))
    good = np.isfinite(pitch)
    # An octave error or a consonant should not pull both adjacent vowels.
    breaks = np.flatnonzero((~good[1:]) | (~good[:-1]) | (abs(np.diff(pitch))>110))+1
    for first,last in zip(np.r_[0,breaks],np.r_[breaks,len(pitch)]):
        if last-first<6:
            continue
        segment = pitch[first:last]
        width = max(1,round(4*sigma))
        extended = np.pad(segment,width,mode="reflect",reflect_type="odd")
        smooth = gaussian_filter1d(extended,sigma)[width:-width]
        values[first:last] = np.clip(smooth-segment,-80,80)
    return values


def register_error(pitch,target,sigma):
    """Follow slow pitch errors without deriving a melody from unvoiced frames."""
    good = np.isfinite(pitch) & (abs(pitch)<900)
    error = np.where(good,np.clip(target-pitch,-180,180),0.)
    # Normalize only where the window contains enough voiced sound.
    mass = gaussian_filter1d(good.astype(float),sigma)
    return gaussian_filter1d(error,sigma)/np.maximum(.55,mass)


def lift(pitch,register,times,starts,params):
    """Apply separate register and phrase-entry corrections in voiced regions."""
    upper,lower,attack,offset = params
    if not np.isfinite(params).all() or len(starts)==0:
        raise ValueError("Expected finite pitch settings and clause onsets")
    sigma = .045*RATE/(times[1]-times[0])
    weight = np.where(register>=0,upper,lower)
    delta = weight*register_error(pitch,register,sigma)
    elapsed = times-np.asarray(starts)[np.maximum(0,np.searchsorted(starts,times,side="right")-1)]
    entry = np.exp(-np.maximum(0,elapsed)/(.36*RATE))
    voice = gaussian_filter1d(np.isfinite(pitch).astype(float),sigma)
    return np.clip(delta+voice*(offset+attack*entry),-150,150)


def correction(expression,score,warp,hop,register_target=None,register_weight=1.):
    from experiments.archive.intonation import mix_bent
    from experiments.archive.midi_speech import play_notes

    bank = dict(units=list(expression.units.values()),bend_range=expression.bend_range,
                osc_detune=expression.detune)
    mix = mix_bent(play_notes(score["messages"],bank),expression.load)
    centres = np.rint(warp).astype(int)
    protect = bool(expression.model.get("protect_noise"))
    frames = [contour(mix,centres[i:i+128],brightness=protect) for i in range(0,len(centres),128)]
    pitch = np.concatenate([f[0] for f in frames])
    high = np.concatenate([f[2] for f in frames]) if protect else None
    delta = residual(pitch,.018*RATE/hop)
    if register_target is not None:
        delta += register_weight*register_error(pitch,register_target,.055*RATE/hop)
    if gain := expression.model.get("accent",{}).get("feedback"):
        from experiments.archive.accent import contrast_groups, feedback
        depth = expression.model["pitch_feedback"]
        delta += gain/depth*feedback(contrast_groups(score["events"]),np.arange(len(pitch))*hop,
                                     pitch+depth*delta,1,125)
    if gain := expression.model.get("direction_feedback"):
        from experiments.archive.vowel_direction import steer
        depth = expression.model["pitch_feedback"]
        delta += gain/depth*steer(score["events"],pitch+depth*delta,hop)
    if params := expression.model.get("register_lift"):
        times = np.arange(len(pitch))*hop
        register,_ = expression.melody(score["events"],times)
        starts = [score["events"][c["first_event"]]["at"] for c in score["clauses"]]
        delta += lift(pitch,register,times,starts,params)/expression.model["pitch_feedback"]
    # The MIDI value controls the interval after the event.
    return .5*(delta+np.r_[delta[1:],0.]),pitch,high


def smooth_voice(pitch, initial, desired, limits, weight):
    """Fit a bounded controller trajectory to the predicted acoustic pitch motion."""
    if not np.isfinite(weight) or weight<=0:
        raise ValueError("Expected positive acoustic smoothing weight")
    # The 24 ms pitch estimator integrates several control intervals. Blur
    # their changes with a symmetric kernel and centre them between knots.
    def response(x):
        return gaussian_filter1d(x,1.25,mode="constant")

    active = np.isfinite(pitch)
    steps = np.diff(pitch)
    linked = active[1:] & active[:-1] & (abs(steps)<180)
    if not linked.any():
        return desired.copy()
    steps = np.where(linked,steps,0.)
    low,high = limits
    x = desired.copy()
    # Projected gradient for ||x-desired||^2 + weight*||D(p+K(x-initial))||^2.
    # The gradient kernel K is contractive and the difference norm is at most 2.
    rate = 1/(1+4*weight)
    for _ in range(18):
        change = response(x-initial)
        movement = steps+np.diff(.5*(change+np.r_[0.,change[:-1]]))
        movement *= linked
        gradient = np.r_[-movement,0.]+np.r_[0.,movement]
        gradient = response(.5*(gradient+np.r_[gradient[1:],0.]))
        x = np.clip(x-rate*(x-desired+weight*gradient),low,high)
    return x


def glide_steps(pitch, linked, gain):
    """Estimate the local glide from context on each side of a wheel interval."""
    if not np.isfinite(gain) or gain < 0:
        raise ValueError("Expected nonnegative glide gain")
    # Average sustained motion across up to 80 ms. Stop at unvoiced
    # boundaries and octave jumps. Fade the estimate for short stretches.
    steps = np.where(linked, np.diff(pitch), 0.)
    edges = np.arange(len(pitch))
    breaks = np.r_[True, ~linked]
    left = np.maximum.accumulate(np.where(breaks, edges, 0))[:-1]
    right = np.minimum.accumulate(np.where(np.r_[~linked, True], edges, len(pitch))[::-1])[::-1][1:]
    start = np.maximum(left, edges[:-1]-9)
    stop = np.minimum(right, edges[1:]+9)
    total = np.r_[0., np.cumsum(steps)]
    slope = (total[stop]-total[start])/np.maximum(12, stop-start)
    return np.where(linked, gain*np.clip(slope, -12., 12.), 0.)


# Each MIDI knot acts over the following interval. Average neighbouring
# controls before modelling the 24 ms autocorrelation window.
def wheel_response(x):
    # Pad one interval to include the final half weight.
    y = .5*(np.r_[0.,x]+np.r_[x,0.])
    return gaussian_filter1d(y,1.25,mode="constant")[:-1]


def wheel_adjoint(y):
    x = gaussian_filter1d(np.r_[y,0.],1.25,mode="constant")
    return .5*(x[:-1]+x[1:])


def smooth_turns(pitch, initial, desired, limits, weight, damping=0., glide=0., inertia=0.):
    """Penalize changes of pitch slope while preserving linear glides."""
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Expected positive pitch curvature weight")
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("Expected nonnegative controller damping")
    if not np.isfinite(inertia) or inertia < 0:
        raise ValueError("Expected nonnegative wheel curvature weight")
    low, high = limits
    valid = np.isfinite(pitch)
    step = valid[1:] & valid[:-1] & (abs(np.diff(pitch)) < 180.)
    active = step[:-1] & step[1:]
    if not active.any():
        return np.clip(desired,low,high)
    turns = np.where(active,np.diff(pitch,2),0.)
    # Bound the squared operator norm by the squared L1 norm of the
    # second difference of the smoothed interval response. Zero extension
    # at the boundaries is also used by the adjoint.
    impulse = np.zeros(21)
    impulse[10] = 1.
    bound = np.sum(abs(np.diff(wheel_response(impulse),2)))**2
    # Penalize both measured pitch steps and raw wheel steps to avoid
    # chasing fluctuations faster than the pitch analysis can resolve.
    slope = 18. if damping else 0.
    slopes = np.where(step,np.diff(pitch),0.)
    if glide:
        slopes -= glide_steps(pitch + wheel_response(desired-initial), step, glide)
    slope_bound = np.sum(abs(np.diff(wheel_response(impulse))))**2
    rate = 1/(1+weight*bound+slope*slope_bound+4*damping+16*inertia)
    momentum = (1-np.sqrt(rate))/(1+np.sqrt(rate))
    previous = x = np.clip(desired,low,high)
    for _ in range(24):
        y = x+momentum*(x-previous)
        delta = wheel_response(y-initial)
        error = turns+np.diff(delta,2)*active
        gradient = wheel_adjoint(np.diff(np.pad(error,2),2))
        update = y-desired+weight*gradient
        if damping:
            movement = slopes+np.diff(delta)*step
            update -= slope*wheel_adjoint(np.diff(np.pad(movement,1)))
            update -= damping*np.diff(np.pad(np.diff(y),1))
        if inertia:
            update += inertia*np.diff(np.pad(np.diff(y, 2), 2), 2)
        previous,x = x,np.clip(y-rate*update,low,high)
    return x
