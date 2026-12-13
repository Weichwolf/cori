# SPDX-License-Identifier: GPL-3.0-only
"""Estimate the spectral correction to a performed vowel from the MIDI preview."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import freqz

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.midi_speech import DIN_FRAMES
from experiments.archive.phone_envelope import FILTERS, KNOTS, SIZE


def inputs(profiles,cents):
    """First-order inverse dilation on the mel grid, in dB per band."""
    centres = 700*np.expm1(KNOTS[1:-1]*np.log(10)/2595)
    smooth = gaussian_filter1d(profiles,1.25,axis=1)
    slope = np.gradient(smooth,np.log(centres),axis=1)
    shift = slope*np.asarray(cents)[:,None]*(np.log(2)/1200)
    return shift-shift.mean(1,keepdims=True)


def prediction(profiles,cents,model):
    delta = inputs(profiles,cents)
    if "bias" in model:
        delta = (np.asarray(model["bias"])[None,:]/100+
                 np.asarray(model["bend"])[None,:]*np.asarray(cents)[:,None]/20000+
                 delta*model["slope"]/100)
    return np.clip(delta*model.get("strength",1.),-6.,6.)


@lru_cache(maxsize=12)
def options(settings,depth,limit):
    """Estimate each steady-state response relative to the original path."""
    from experiments.archive.speech_filter import coefficients
    if not (type(depth) is int and type(limit) is int and 0<depth<=limit<=48):
        raise ValueError("Expected a bounded filter depth")
    def transfer(cutoff,resonance,mix):
        b,a = coefficients(cutoff,resonance)
        if np.max(abs(np.roots(a)))>=1:
            raise ValueError("Unstable filter response")
        _,h = freqz(b,a,worN=np.linspace(0,np.pi,SIZE//2+1))
        return abs(1+(h-1)*mix/128)**2
    base = transfer(*settings,depth)
    controls = [(*settings,depth),(*settings,0)]
    controls.extend((c,r,d) for c in range(64,113,4) for r in (18,34,46)
                    for d in sorted({limit//2,limit}))
    power = np.stack([transfer(*p)/base for p in controls])
    response = 10*np.log10((power@FILTERS.T)/FILTERS.sum(axis=1))
    return np.asarray(controls),response-response.mean(axis=1,keepdims=True)


def slots(times,start,end):
    """Find space for two filter edits while preserving every existing timestamp."""
    from bisect import bisect_left
    gap = DIN_FRAMES+2
    i = bisect_left(times,start)
    if i:
        start = max(start,times[i-1]+gap)
    while start+gap<=end:
        if i==len(times) or start+2*gap<=times[i]:
            return start,start+gap
        start = times[i]+gap
        i += 1
    return None


def groups(messages):
    """Combine adjacent vowel pulses until a dry interval allows retuning."""
    times = [t for t,_ in messages]
    runs = []
    release = None
    for i,(t,m) in enumerate(messages):
        if m[0]!=0xb0|CHANNEL or m[1]!=53:
            continue
        if not m[2]:
            release = t
            continue
        if not runs or release is not None:
            space = slots(times,0 if release is None else release+round(.03*RATE),t-DIN_FRAMES)
            if space or not runs:
                runs.append((space,[]))
        release = None
        runs[-1][1].append(i)
    if runs and release is None:
        raise ValueError("Expected final dry reset")
    reset = slots(times,release+round(.03*RATE),times[-1]) if runs else None
    return runs,reset


def correct(score,expression,model):
    from experiments.archive.intonation import wheel_phase, PHASE_ONE, mix_bent
    from experiments.archive.measure_bend_spectrum import shape
    from experiments.archive.midi_speech import play_notes
    messages = score["messages"]
    runs,reset = groups(messages)
    if not runs:
        return
    if not expression.model.get("din_schedule") or not expression.parallel_bp12:
        raise ValueError("Bend filtering needs scheduled MIDI and a parallel BP12 patch")
    settings = tuple(expression.parallel_bp12)
    depth = expression.model["balance_depth"]
    controls,response = options(settings,depth,model["limit"])
    bank = dict(units=list(expression.units.values()),bend_range=expression.bend_range,
                osc_detune=expression.detune,parallel_bp12=settings)
    preview = play_notes(messages,bank)
    if preview.get("filter_changes"):
        raise ValueError("Expected static filter before bend correction")
    from experiments.archive.speech_filter import parallel
    from experiments.archive.breath import apply_control
    # Oscillator playback and CC2 are unchanged by the trial filter path.
    dry = mix_bent(dict(preview,breath=[],balance=[]),expression.load)
    def render(path):
        mix = parallel(dry,path["balance"],settings,path.get("filter_changes",()))
        return apply_control(mix,preview["breath"]) if preview.get("breath") else mix
    signal = render(preview)
    phase = wheel_phase(preview)
    balance = [i for i,(_,msg) in enumerate(messages) if msg[:2]==[0xb0|CHANNEL,53]]
    stops = {i:messages[j][0] for i,j in zip(balance,balance[1:])}
    times = []
    owner = []
    for j,(_,indexes) in enumerate(runs):
        for i in indexes:
            t,m = messages[i]
            if m[2]<depth*.7:
                continue
            stop = stops[i]
            for centre in range(t+round(.005*RATE),stop,round(.012*RATE)):
                if SIZE//2<=centre<len(signal)-SIZE//2:
                    times.append(centre)
                    owner.append(j)
    if not times:
        return
    t = np.asarray(times)
    cents = 1200*np.log2((phase[t+SIZE//2]-phase[t-SIZE//2])/(PHASE_ONE*SIZE))
    target = prediction(shape(signal,t),cents,model)
    sums = np.zeros((len(runs),target.shape[1]))
    np.add.at(sums,owner,target)
    means = sums/np.maximum(1,np.bincount(owner,minlength=len(runs)))[:,None]
    errors = np.mean((means[:,None,:]-response)**2,axis=2)
    errors[:,1:] += .04
    edits = []
    current = settings
    def tune(space,pair):
        nonlocal current
        if current!=pair:
            for time,cc,old,new in zip(space,(80,81),current,pair,strict=True):
                if new!=old:
                    edits.append((time,[0xb0|CHANNEL,cc,int(new)]))
            current = pair
    for j,(space,indexes) in enumerate(runs):
        choice = errors[j].argmin()
        # The final group must restore the patch even in a short streaming block.
        if not space or (j==len(runs)-1 and not reset):
            choice = 0
        c,r,mix = controls[choice]
        tune(space,(c,r))
        for i in indexes:
            m = messages[i][1]
            m[2] = int(round(m[2]*mix/depth))
    tune(reset,settings)
    score["messages"] = sorted(messages+edits,key=lambda item:item[0])
    if model.get("match_gain"):
        wet = render(play_notes(score["messages"],bank))
        compensate(messages,signal,wet)


def compensate(messages,source,filtered):
    """Match original preview power on existing CC2 intervals without adding messages."""
    knots = [(t,m) for t,m in messages if m[:2]==[0xb0|CHANNEL,2]]
    if len(knots)<3:
        return
    times = np.array([t for t,_ in knots])
    def energy(samples):
        power = np.r_[0.,np.cumsum(np.square(samples,dtype=float))]
        # Include the mean delay of the five millisecond control ramp.
        margin = round(.009*RATE)
        start = np.maximum(0,times[:-1]-margin+round(.0025*RATE))
        end = np.minimum(len(samples),times[1:]+margin+round(.0025*RATE))
        return power[end]-power[start]+(end-start)*1e4
    ratio = np.sqrt(energy(source)/energy(filtered)).clip(.8,1.25)
    for (_,m),scale in zip(knots[1:-1],ratio[1:],strict=True):
        if m[2]:
            m[2] = min(127,max(1,round(m[2]*scale)))
