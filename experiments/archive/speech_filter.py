# SPDX-License-Identifier: GPL-3.0-only
"""Experimental parallel BP12 driven by oscillator balance (CC53)."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import lfilter

from experiments.archive.bank import CHANNEL, RATE
from inference.frontend.text import VOWELS, SONORANTS


def coefficients(cutoff, resonance):
    """Ordinary BP12 coefficient words normalized for the linear recurrence."""
    if not 0 <= cutoff <= 127 or not 0 <= resonance <= 127:
        raise ValueError("Expected seven-bit filter controls")
    full = 1 << 24
    half = full//2
    freq = 440*2**((cutoff-76)/12)
    g = round(half*np.sin(2*np.pi*freq/RATE))
    f = (cutoff-64)<<17
    r = int(half-full*(1041026281/2**30)**resonance)
    damping = 0x3e0000*full-2*0x420000*r
    if damping < 0:
        damping //= 2
    damping = max(min(half-1,damping//full)*full,-0x30000*full+2*0x60000*f)
    e = (damping-2*(damping//full)*g)//full
    t = 0x400000*full-2*g*g-2*e*g
    a1 = (2*t)//full if t <= 0x400000*full else 2*(t//full)
    a2 = (-0x400000*full+4*e*g)//full
    return np.array([g,0,-g])/0x400000, np.array([0x400000,-a1,-a2])/0x400000


def swept_bandpass(signal, settings, changes):
    """Reconstruct the delay state from actual input and output at CC edits."""
    from functools import lru_cache

    @lru_cache(maxsize=256)
    def stable(cutoff, resonance):
        b, a = coefficients(cutoff, resonance)
        if np.max(abs(np.roots(a))) >= 1:
            raise ValueError("Unstable BP12 settings")
        return b, a

    result = np.zeros(len(signal))
    controls = list(settings)
    start = 0
    for end, key, value in [*changes, (len(signal), 80, settings[0])]:
        if key not in (80, 81) or not start <= end <= len(signal):
            raise ValueError("Invalid filter change")
        if end > start:
            b, a = stable(*controls)
            # Direct form II transposed state for the new coefficients.
            z1 = b[2]*signal[start-1]-a[2]*result[start-1] if start else 0.
            z0 = b[1]*signal[start-1]-a[1]*result[start-1] if start else 0.
            if start >= 2:
                z0 += b[2]*signal[start-2]-a[2]*result[start-2]
            result[start:end], _ = lfilter(b, a, signal[start:end], zi=[z0, z1])
        controls[key-80] = value
        start = end
    return result


def parallel(mix, events, settings, changes=()):
    b,a = coefficients(*settings)
    if np.max(abs(np.roots(a))) >= 1:
        raise ValueError("Unstable BP12 settings")
    balance = np.zeros(len(mix))
    for (start,value),(end,_) in zip(events,[*events[1:],(len(mix),0)],strict=True):
        balance[start:end] = value/128
    width = round(.005*RATE)|1
    wet = uniform_filter1d(balance,width,origin=width//2,mode="constant")
    filtered = swept_bandpass(mix*wet,settings,changes) if changes else lfilter(b,a,mix*wet)
    return np.rint(mix*(1-wet)+filtered).astype(np.int32)


def transient_mask(preview, grid):
    """Keep bright BP12 gestures away from isolated treble peaks."""
    if preview is None:
        raise ValueError("Transient protection requires a dry breath preview")
    # A first difference emphasizes treble. Inspect 30 ms around the
    # centre, including the adjacent CC steps used for interpolation.
    step = round(.010*RATE)
    edge = np.diff(np.asarray(preview, dtype=float))
    padded = np.pad(edge,(step, max(0, len(grid)*step+step-len(edge))))
    blocks = padded[:(len(grid)+2)*step].reshape(-1,step)
    peaks = np.max(abs(blocks),axis=1)
    power = np.mean(blocks**2,axis=1)
    peak = np.maximum.reduce((peaks[:-2],peaks[1:-1],peaks[2:]))
    mean = (power[:-2]+power[1:-1]+power[2:])/3
    # 18 dB peak-to-RMS headroom leaves sustained noise alone.
    return peak**2 <= 64*mean


def balance_messages(score, expression, frame, depth, preview=None):
    """Blend in BP12 at selected phone centres while retaining the dry path."""
    from experiments.archive.phone_envelope import family
    target = expression.model.get("balance_family")
    if target and (target not in ("C","F","N","V") or not expression.parallel_bp12
                   or not 0 < depth <= 127):
        raise ValueError("Expected a phone family, parallel BP12 and valid mix depth")
    knots = []
    for event in score["events"]:
        u = expression.units[event["file"]]
        marks = [u["start"],*[u["start"]+x for x in u.get("anchors",[])],u["stop"]]
        for label,mark in zip(u["phones"],marks,strict=True):
            value = 1 if label[0] in VOWELS or label[0] in SONORANTS else 0
            if target:
                value = family(label)==target
            knots.append((frame(event["at"]+mark),depth*value))
    if target:
        # Only cover the inner 60 ms of a phone. Avoid carrying the wet
        # path through a gap or into the centre of the neighbouring vowel.
        knots.sort()
        step = round(.010*RATE)
        grid = np.arange(0,knots[-1][0]+5*step+1,step)
        times,levels = map(np.asarray,zip(*knots))
        nearest = np.searchsorted((times[:-1]+times[1:])/2,grid)
        active = (levels[nearest]>0) & (abs(times[nearest]-grid)<=3*step)
        if expression.model.get("protect_transients"):
            active &= transient_mask(preview,grid)
        curve = np.convolve(active,[.25,.5,.25],mode="same")
        previous = 0
        for tick,value in zip(grid,curve,strict=True):
            v = round(depth*value)
            if v != previous:
                yield int(tick),[0xb0|CHANNEL,53,v]
                previous = v
        return
    times,levels = zip(*sorted(knots))
    grid = np.arange(0,times[-1]+1,round(.010*RATE))
    curve = gaussian_filter1d(np.interp(grid,times,levels,left=0,right=0),1.3)
    previous = None
    for tick,value in zip(grid,curve,strict=True):
        v = round(value)
        if v != previous:
            yield int(tick),[0xb0|CHANNEL,53,v]
            previous = v
    if previous:
        yield times[-1],[0xb0|CHANNEL,53,0]


def vowel_profiles(targets):
    """Quantize inventory vowel envelopes to one dB per step."""
    from experiments.archive.phone_timing import ALPHABET
    return {k:"".join(ALPHABET[i] for i in np.rint(v[:-1]).astype(int).clip(-32,31)+32)
            for k,v in targets.items()
            if "_" not in k and k[0] in VOWELS}


def best_balance(dry,wet,expected,depth):
    """Fit a parallel mix to normalized mel-band power, including phase."""
    from experiments.archive.phone_envelope import FILTERS, WINDOW, SIZE

    def transform(samples):
        return np.fft.rfft(samples*WINDOW,axis=-1)/(32768*SIZE/2)

    a = transform(dry)
    delta = transform(wet)-a
    # Integrate the quadratic before testing controller values. The cross
    # term matters where the bandpass output lags the original waveform.
    base = abs(a)**2@FILTERS.T
    cross = (2*(a.conj()*delta).real)@FILTERS.T
    change = abs(delta)**2@FILTERS.T
    choices = np.linspace(0,depth,10)
    x = choices[:,None,None]/128
    bands = 10*np.log10(np.maximum(1e-9,base+x*(cross+x*change)))
    errors = np.var(bands-expected,axis=2)
    return choices[errors.argmin(axis=0)]


def adaptive_messages(score,expression,frame,depth):
    """Analyze the planned dry performance. Emit only CC53 for playback."""
    from functools import lru_cache
    from experiments.archive.intonation import mix_bent
    from experiments.archive.midi_speech import play_notes
    from experiments.archive.phone_envelope import SIZE
    from experiments.archive.speech import pcm_file

    from experiments.archive.phone_timing import ALPHABET
    profiles = {k:[ALPHABET.index(c)-32 for c in v]
                for k,v in expression.model["filter_vowels"].items()}
    if not expression.parallel_bp12 or not 0<depth<=127:
        raise ValueError("Expected a configured BP12 and positive seven-bit depth")
    b,a = coefficients(*expression.parallel_bp12)
    if np.max(abs(np.roots(a)))>=1:
        raise ValueError("Unstable BP12 settings")

    @lru_cache(maxsize=256)
    def load(path):
        return pcm_file(expression.directory,path,raw=True)

    bank = dict(units=list(expression.units.values()),bend_range=expression.bend_range,
                osc_detune=expression.detune)
    dry = mix_bent(play_notes(score["messages"],bank),load)
    knots = []
    for event in score["events"]:
        unit = expression.units[event["file"]]
        start = unit["start"]
        marks = [start,*[start+x for x in unit.get("anchors",[])],event["stop"]]
        for label,mark in zip(unit["phones"],marks,strict=True):
            knots.append((frame(event["at"]+mark),label))
    knots.sort(key=lambda item:item[0])
    times = np.asarray([t for t,_ in knots])
    step = round(.010*RATE)
    grid = np.arange(0,times[-1]+1,step)
    nearest = np.searchsorted((times[:-1]+times[1:])/2,grid)
    selected = [i for i,k in enumerate(nearest) if knots[k][1] in profiles
                and abs(grid[i]-times[k])<.085*RATE]
    if not selected:
        return
    expected = np.asarray([profiles[knots[nearest[i]][1]] for i in selected])
    idx = (grid[selected,None]+np.arange(SIZE)-SIZE//2).clip(0,len(dry)-1)
    if expression.model.get("sweep"):
        from experiments.archive.filter_path import messages, held_messages
        route = held_messages if expression.model["sweep"] == "held" else messages
        yield from route(grid, selected, dry[idx], expected, depth, expression.parallel_bp12)
        return
    wet = lfilter(b,a,dry)
    levels = np.zeros(len(grid))
    levels[selected] = best_balance(dry[idx],wet[idx],expected,depth)
    curve = gaussian_filter1d(levels,1.4,mode="constant")
    previous = 0
    for t,value in zip(grid,curve,strict=True):
        control = round(value)
        if control!=previous:
            yield int(t),[0xb0|CHANNEL,53,control]
            previous = control
    if previous:
        yield int(times[-1]),[0xb0|CHANNEL,53,0]


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    from experiments.archive.phone_envelope import learn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--depth",type=int,required=True)
    args = parser.parse_args()
    if not 1<=args.depth<=127:
        parser.error("Expected a positive seven-bit depth")
    if args.output.exists():
        parser.error("Use a new output file")
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    profiles = vowel_profiles(learn(args.corpus))
    if not profiles:
        parser.error("No inventory vowel profiles")
    model.update(balance_depth=args.depth,filter_vowels=profiles)
    with args.output.open("x") as stream:
        json.dump(model,stream,ensure_ascii=False,separators=(",",":"))
