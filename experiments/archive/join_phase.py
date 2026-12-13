# SPDX-License-Identifier: GPL-3.0-only
"""Select MIDI trigger times using periodicity through a bent sample overlap."""

from functools import lru_cache
import numpy as np
from scipy.fft import next_fast_len

from experiments.archive.bank import RATE, join_weight
from experiments.archive.intonation import PHASE_ONE, interpolate, wheel_phase
from experiments.archive.midi_speech import play_notes
from experiments.archive.sample_onsets import catalogue_key
from experiments.archive.vowel_loop import LEAD, extend, release

RADIUS = round(.003*RATE/4)*4
STRIDE = 4


def period_motion(signals, lag):
    """Estimate pitch motion over the overlap at the search stride."""
    # Four periods per analysis window, shifted by one period each time.
    frames = np.stack([signals[:,i*lag:(i+4)*lag] for i in range(3)],axis=1)
    frames -= frames.mean(axis=2,keepdims=True)
    offsets = np.arange(round(.85*lag),round(1.18*lag)+1)
    # Only the correlation through the last searched lag needs zero padding.
    size = next_fast_len(4*lag+int(offsets[-1]),real=True)
    corr = np.fft.irfft(abs(np.fft.rfft(frames,n=size))**2,n=size)[...,offsets]
    power = np.pad(np.cumsum(frames**2,axis=2),((0,0),(0,0),(1,0)))
    corr *= 2/(1+power[...,[-1]]-power[...,offsets]+power[...,-offsets-1])
    peak = np.argmax(corr[...,1:-1],axis=2)+1
    a,b,c = np.take_along_axis(corr,peak[...,None]+[-1,0,1],axis=2).T
    fraction = np.clip(.5*(c-a)/np.maximum(1e-9,2*b-a-c),-.5,.5)
    periods = offsets[peak]+fraction.T
    steps = 1200*np.diff(np.log2(periods),axis=1)
    # Penalize weak periodicity as well as abrupt shifts. A missing peak
    # should never make a noisy join appear to be perfectly steady.
    return np.mean(np.minimum((steps/40)**2,9)+4*(1-b.T[:,1:]),axis=1)


def cycle_loss(signals, lag):
    """Score low-frequency residual across the six-cycle overlap window."""
    # At the search rate five taps place the first null near 2.2 kHz.
    sums = np.pad(signals.cumsum(axis=1), ((0,0),(1,0)))
    low = (sums[:,5:]-sums[:,:-5])*.2
    low -= low.mean(axis=1,keepdims=True)
    offsets = np.arange(round(.85*lag),round(1.15*lag)+1)
    size = next_fast_len(low.shape[1]+int(offsets[-1]),real=True)
    power = np.pad((low**2).cumsum(axis=1),((0,0),(1,0)))
    both = power[:,[-1]]-power[:,offsets]+power[:,-offsets-1]
    correlation = np.fft.irfft(abs(np.fft.rfft(low,n=size))**2,n=size)[:,offsets]
    error = 1-2*correlation/(1+both)
    # Suppress distinctions below -25 dB where integer lag dominates.
    return 10*np.log10(.003+np.maximum(0,error.min(axis=1)))


def low_band_motion(magnitude, lag):
    """Penalize abrupt energy changes below 1.1 kHz at a voiced splice."""
    frequency = RATE/(STRIDE*lag)
    split = max(1, int(450/frequency))
    high = min(magnitude.shape[2], int(1100/frequency))
    power = magnitude[:, :, :high]**2
    groups = np.stack((power[:, :, :split].sum(axis=2),
                       power[:, :, split:].sum(axis=2)), axis=2)
    # Ignore deep nulls below -30 dB relative to the strongest local band.
    floor = np.maximum(1., groups.max(axis=(1,2), keepdims=True)*.001)
    steps = np.diff(10*np.log10(groups+floor), axis=1)
    return (steps[:, :, 0]**2+.5*steps[:, :, 1]**2).mean(axis=1)


def harmonic_motion(signals,lag,colour=0.,low_band=0.):
    """Compare harmonic phase advance across successive two-period windows."""
    frames = signals.reshape(len(signals),6,lag)
    windows = np.concatenate((frames[:,:-1],frames[:,1:]),axis=2)
    # A two-cycle Hann window places adjacent harmonics two bins apart.
    partials = np.fft.rfft(windows*np.hanning(2*lag+1)[:-1],axis=2)[:,:,2:18:2]
    magnitude = np.abs(partials)
    strength = np.sqrt(magnitude)
    step = partials[:,1:]*partials[:,:-1].conj()
    unit = step/np.maximum(1.,np.abs(step))
    # Give the overtones a vote while ignoring phase near spectral nulls.
    weight = np.minimum.reduce([strength[:,:-2],strength[:,1:-1],strength[:,2:]])
    error = np.abs(unit[:,1:]-unit[:,:-1])**2
    cost = (weight*error).sum(axis=(1,2))/np.maximum(1.,weight.sum(axis=(1,2)))
    if low_band:
        if not np.isfinite(low_band) or low_band < 0:
            raise ValueError("Expected a nonnegative low band weight")
        cost += low_band*low_band_motion(magnitude, lag)
    if colour:
        if not np.isfinite(colour) or colour < 0:
            raise ValueError("Expected a nonnegative harmonic colour weight")
        # Compare distributions of harmonic magnitudes independently of
        # gain. A short-lived cancellation costs more than a gradual change.
        profile = strength/np.sqrt(np.maximum(1., magnitude.sum(axis=2, keepdims=True)))
        distance = .5*np.sum(np.diff(profile, axis=1)**2, axis=2)
        cost += colour*(distance.mean(axis=1)+distance.max(axis=1))
    return cost


def loss(signals, lag, shifts, depth, balance=0, motion=0):
    """Compare successive periods in five windows and limit local level errors."""
    width = signals.shape[1]
    ramp = np.linspace(0,1,5)
    start = np.rint(ramp*(width-2*lag)).astype(int)
    powers = signals**2
    sums = np.pad(powers.cumsum(axis=1),((0,0),(1,0)))
    cross = (signals[:,:-lag]*signals[:,lag:]).cumsum(axis=1)
    cross = np.pad(cross,((0,0),(1,0)))
    xy = cross[:,start+lag]-cross[:,start]
    total = sums[:,start+2*lag]-sums[:,start]
    mismatch = 1-2*xy/(total+1)
    db = 10*np.log10(total/(2*lag)+1)
    target = db[:,:1]*(1-ramp)+db[:,-1:]*ramp
    error = np.mean((db-target)**2,axis=1)
    if balance:
        # Measure a single glottal period where the fades actually meet.
        starts = np.rint((width-lag)/2+shifts/(2*STRIDE)).astype(int)
        windows = (sums[:,lag:]-sums[:,:-lag])/lag
        rows = np.arange(len(shifts))
        centre = windows[rows,starts]
        before = windows[rows,starts-2*lag]
        after = windows[rows,starts+2*lag]
        delta = 10*np.log10((1+centre)/np.sqrt((1+before)*(1+after)))
        error += balance*(delta**2+3*np.maximum(0,abs(delta)-2)**2)
    if motion:
        error += motion*period_motion(signals,lag)
    return error+depth*np.mean(mismatch,axis=1)+1.2*(shifts/RADIUS)**2


def costs(signals,lag,shifts,depth,model):
    values = loss(signals,lag,shifts,depth,model.get("phase_balance",0),
                  model.get("phase_motion",0))
    if weight := model.get("phase_harmonics"):
        values += weight*harmonic_motion(signals,lag,model.get("phase_colour",0.),
                                         model.get("phase_low_band",0.))
    if weight := model.get("phase_cycle"):
        values += weight*cycle_loss(signals,lag)
    return values


def release_search(tail,t,head,candidates,losses,lag,depth,model,gate,room):
    """Refine the best legal attacks together with the preceding loop's Note Off."""
    limit = model["phase_release_ms"]
    if not 0<limit<=3:
        raise ValueError("Expected up to three milliseconds of release search")
    choices = model.get("phase_release_choices",1)
    if not isinstance(choices,int) or not 1<=choices<=16:
        raise ValueError("Expected 1 to 16 attack candidates")
    radius = round(limit*RATE/1000)
    moves = np.unique(np.rint(np.linspace(-radius,radius,9)).astype(int))
    moves = moves[(moves>-gate)&(moves<room)]
    if 0 not in moves:
        raise ValueError("Invalid original loop gate")
    best = np.argsort(losses)[:choices]
    shifts = np.tile(candidates[best],len(moves))
    delay = np.repeat(moves,len(best))
    elapsed = t[None,:]-delay[:,None]
    fade = np.where(elapsed<0,1.,np.take(release(),elapsed,mode="clip"))
    mixed = tail*fade+head[np.tile(best,len(moves))]
    values = costs(mixed,lag,shifts,depth,model)+1.2*(delay/RADIUS)**2
    k = int(values.argmin())
    return int(shifts[k]),int(delay[k])


def align(score, expression, depth, *, load=None):
    """Adjust eligible attacks and optionally loop gates under the shared wheel."""
    from experiments.archive.speech import pcm_file

    if load is None:
        from functools import partial
        load = partial(pcm_file,expression.directory,raw=True)

    messages = score["messages"]
    deferred = expression.model.get("defer_release")
    if deferred:
        if not expression.model.get("din_schedule") or expression.model.get("phase_release_choices",1)!=1:
            raise ValueError("Deferred releases require serial scheduling and a fixed attack")
        score["release_moves"] = {}

    bank = dict(units=list(expression.units.values()),bend_range=expression.bend_range,osc_detune=expression.detune)
    dry = play_notes(messages,bank)
    phase = wheel_phase(dry)
    @lru_cache(maxsize=None)
    def timeline(rate):
        return phase if rate == RATE else wheel_phase(dry,rate)

    def arrival(note, onset, anchor):
        # Anchors use output frames, while interpolation addresses stored PCM.
        rate = note.get("storage_rate",RATE)
        clock = timeline(rate)
        return np.searchsorted(clock,clock[onset]+anchor*PHASE_ONE*rate//RATE)

    wheel = np.zeros(len(phase),dtype=int)
    last,value = 0,0
    for stamp,v in dry["wheel"]:
        wheel[last:stamp] = value
        last,value = stamp,v
    wheel[last:] = value
    notes = dry["events"]
    ids = [i for i,(_,msg) in enumerate(messages) if msg[0]&240==144 and msg[2]]
    if len(notes)!=len(score["events"]):
        raise ValueError("Mismatch between note triggers and source regions")
    releases = {(stamp,m[1]):i for i,(stamp,m) in enumerate(messages)
                if m[0]&240==128 or (m[0]&240==144 and not m[2])}
    prior_off = {}
    earliest = []
    for event,note in zip(score["events"],notes,strict=True):
        key = event["key"]
        earliest.append(prior_off.get(key,-1)+1)
        prior_off[key] = note["at"]+note.get("gate",note["frames"])
    for j in range(1,len(notes)):
        left,right = notes[j-1:j+1]
        a,b = score["events"][j-1:j+1]
        label = b["phones"][0]
        if (a["phones"][-1]!=label or join_weight(label)<=1 or a["key"]==b["key"]
                or min(a["pitch_end"],b["pitch_start"])<=0
                or (not expression.model.get("mixed_phase") and
                    (left.get("storage_rate",RATE)!=RATE or right.get("storage_rate",RATE)!=RATE))):
            continue
        if a["source_join"][0]==b["source_join"][0] and a["source_join"][2]==b["source_join"][1]:
            continue
        previous,at = left["at"],right["at"]
        if "loop" in left:
            centre = previous+left["gate"]+LEAD
        else:
            centre = int(arrival(left,previous,a["stop"]))
        incoming = int(arrival(right,at,b["centre"]))
        if abs(incoming-centre)>RADIUS*2:
            continue
        anchor = (incoming+centre)//2
        if anchor+1>=len(phase):
            continue
        rate = (phase[anchor+1]-phase[anchor])/PHASE_ONE
        pitch = rate*(a["pitch_end"]+b["pitch_start"])/2
        lag = round(RATE/(pitch*STRIDE))
        if not 120<=pitch<=370:
            continue
        points = anchor+np.arange(-3*lag,3*lag)*STRIDE
        if (points[0]<previous or points[-1]>=at+right.get("gate",right["frames"])
                or points[-1]>=len(phase) or points[0]<at-RADIUS-round(.025*RATE)):
            continue
        candidates = np.arange(-RADIUS,RADIUS+1,STRIDE)
        candidates = candidates[(at+candidates>=earliest[j]) & (at+candidates>previous)
                                & (candidates<right.get("gate",right["frames"]))]
        arrivals = arrival(right,at+candidates,b["centre"])
        candidates = candidates[abs(arrivals-centre)<=RADIUS]
        if j+1<len(notes):
            nxt = notes[j+1]["at"]
            candidates = candidates[at+candidates<nxt]
            if "loop" not in right:
                edge = score["events"][j+1]
                target = arrival(notes[j+1],nxt,edge["centre"])
                tails = arrival(right,at+candidates,b["stop"])
                current = arrival(right,at,b["stop"])
                if abs(current-target)<=round(.004*RATE):
                    candidates = candidates[abs(tails-target)<=round(.004*RATE)]
        candidates = np.asarray([s for s in candidates if
            catalogue_key(b["key"],int(wheel[at+s]),expression.detune,expression.bend_range)==b["key"]
            and (not s or wheel[at+s]==wheel[at+s-1])],dtype=int)
        if not len(candidates) or 0 not in candidates:
            continue
        clock = timeline(left.get("storage_rate",RATE))
        pos = clock[points]-clock[previous]
        src = load(left["file"])
        if "loop" in left:
            src = extend(src,left["loop"],int(pos[-1]//PHASE_ONE)+5)
        tail = np.zeros(len(points))
        valid = (pos<len(src)*PHASE_ONE)&(points<previous+left["frames"])
        tail[valid] = interpolate(src,pos[valid])
        if "loop" in left:
            t = points-previous-left["gate"]
            sustained = tail.copy()
            tail[t>=0] *= np.take(release(),t[t>=0],mode="clip")
        src = load(right["file"])
        clock = timeline(right.get("storage_rate",RATE))
        pos = clock[points][None,:]-clock[at+candidates,None]
        head = np.zeros(pos.shape)
        valid = (pos>=0)&(pos<len(src)*PHASE_ONE)
        head[valid] = interpolate(src,pos[valid])
        losses = costs(tail+head,lag,candidates,depth,expression.model)
        chosen = int(candidates[np.argmin(losses)])
        if "loop" in left and expression.model.get("phase_release_ms"):
            stop = previous+left["gate"]
            following = next((k for k in range(j+1,len(notes))
                              if score["events"][k]["key"]==a["key"]),None)
            next_use = notes[following]["at"] if following is not None else len(phase)
            chosen,delay = release_search(sustained,t,head,candidates,losses,lag,depth,
                                          expression.model,left["gate"],next_use-stop)
            if delay and deferred:
                score["release_moves"][j-1] = delay
            elif delay:
                index = releases[stop,a["key"]]
                messages[index] = (stop+delay,messages[index][1])
                if following is not None:
                    earliest[following] = stop+delay+1
        if chosen:
            right["at"] += chosen
            right["frames"] -= chosen
            if "gate" in right:
                right["gate"] -= chosen
            messages[ids[j]] = (at+chosen,messages[ids[j]][1])
    score["messages"] = sorted(messages,key=lambda item:item[0])

def shift_releases(messages,moves):
    """Move selected Note Off events inside existing free DIN intervals."""
    from experiments.archive.midi_speech import DIN_FRAMES
    playing = {}
    ordinal = 0
    for i,(t,m) in enumerate(messages):
        if m[0]&240==144 and m[2]:
            playing[m[1]] = ordinal
            ordinal += 1
        elif m[0]&240 in (128,144):
            attack = playing.pop(m[1],None)
            if attack not in moves:
                continue
            first = messages[i-1][0]+DIN_FRAMES
            last = messages[i+1][0]-DIN_FRAMES if i+1<len(messages) else t
            if not first<=t<=last:
                raise ValueError("Unscheduled release")
            messages[i] = (max(first,min(last,t+moves[attack])),m)
