# SPDX-License-Identifier: GPL-3.0-only
"""Learn spectra between consecutive phone centres for offline sample preparation."""

from collections import defaultdict
import json

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from experiments.archive.phone_envelope import KNOTS, BINS, anchors_for

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, phone
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.phone_envelope import SIZE, WINDOW, RESERVED, spectrum, family

STEPS = 5


def keys(left, right):
    return (left+"|"+right, left+"|*"+family(right), "*"+family(left)+"|"+right)


def learn_transitions(corpus):
    cache = {}
    pairs = defaultdict(list)
    offsets = np.arange(SIZE)-SIZE//2
    for clip in json.loads((corpus/"clips.json").read_bytes()):
        track = clip["track"]
        if track in RESERVED or clip["role"] != "inventory":
            raise ValueError("Expected training-only clips")
        if track > 30:
            continue
        audio = load_pcm(corpus/"decoded",track,cache)
        phones = read_tier(corpus/"textgrids"/(clip["id"]+".TextGrid"),"phones")
        labels = [phone(p) for _,_,p in phones]
        centres = np.array([clip["offset_seconds"]+(a+b)/2 for a,b,_ in phones])
        eligible = [i for i,span in enumerate(np.diff(centres))
                    if .035<=span<=.24 and all(p not in (None,SILENCE) for p in labels[i:i+2])]
        if not eligible:
            continue
        first = np.array(eligible)
        grid = np.linspace(centres[first],centres[first+1],STEPS,axis=1)
        at = np.rint(grid.ravel()*RATE).astype(int)
        frames = audio[(at[:,None]+offsets).clip(0,len(audio)-1)]/32768.
        spectra = spectrum((np.fft.rfft(frames*WINDOW)/(SIZE/2)).T).T
        spectra -= spectra.mean(axis=1,keepdims=True)
        levels = 10*np.log10(1e-10+np.mean(frames**2,axis=1))
        trajectories = np.column_stack((spectra,levels)).reshape(len(first),STEPS,-1)
        for i,row in zip(first,trajectories,strict=True):
            if max(row[:,-1]) < -48:
                continue
            for key in keys(labels[i],labels[i+1]):
                pairs[key].append(row)
    return {key:np.median(rows,axis=0) for key,rows in pairs.items() if len(rows)>=24}


def trajectory(labels, anchors, targets):
    """Blend shared endpoints while retaining the measured diphone interiors."""
    grid = np.linspace(anchors[:-1],anchors[1:],STEPS,axis=1)
    count = (STEPS-1)*(len(labels)-1)+1
    sums = np.zeros((count, next(iter(targets.values())).shape[1]))
    weights = np.zeros(count)
    for i,(left,right) in enumerate(zip(labels,labels[1:])):
        if SILENCE in (left,right):
            continue
        exact,previous,following = keys(left,right)
        segment = slice(i*(STEPS-1),i*(STEPS-1)+STEPS)
        if exact in targets:
            sums[segment] += targets[exact]
            weights[segment] += 1
        else:
            for label,w in ((previous,np.linspace(1,0,STEPS)),(following,np.linspace(0,1,STEPS))):
                if label in targets:
                    sums[segment] += targets[label]*w[:,None]
                    weights[segment] += w
    times = np.r_[grid[:,:-1].ravel(),anchors[-1]]
    return times,sums/np.maximum(weights[:,None],1),np.minimum(weights,1)

def shape(unit, targets, grid, spec, level, depth, gain):
    """Return frame EQ and level correction for a stored one-shot sample."""
    knots,profile,weights = trajectory(unit["phones"],anchors_for(unit),targets)
    ideal = interp1d(knots,profile.T,bounds_error=False,fill_value=(profile[0],profile[-1]))(grid)
    # Suppress correction in quiet closures and at missing targets.
    strength = np.interp(grid,knots,weights)*np.clip((level+55)/21,0,1)*np.clip((ideal[-1]+55)/19,0,1)
    residual = gaussian_filter1d(ideal[:-1]-spec,.72,axis=0)
    correction = gaussian_filter1d(residual,1.65,axis=1).clip(-9,9)*strength
    db = gaussian_filter1d(ideal[-1]-level,2).clip(-6,6)*strength
    adjust = interp1d(KNOTS[1:-1],correction,axis=0,bounds_error=False,fill_value=0)(BINS)
    return 10**(depth*adjust/20),db*gain


def prepare(pcm, unit, targets, depth=.85, gain=0.):
    """Preserve the original cuts, sample length and energy of each analysis frame."""
    from scipy.signal import stft, istft
    from experiments.archive.phone_envelope import HOP
    from experiments.archive.build_bank import valid_cut

    if "loop" in unit:
        # Altering just one side of a loop seam would break its period match.
        return pcm.astype("<i2")
    signal = np.pad(pcm/32768.,(0,max(0,SIZE-len(pcm))))
    _,times,z = stft(signal,fs=RATE,window=WINDOW,nperseg=SIZE,noverlap=SIZE-HOP)
    spec = spectrum(z)
    spec -= spec.mean(axis=0)
    power = abs(z)**2
    level = 10*np.log10(1e-10+power.sum(axis=0)*4/3)
    eq,db = shape(unit,targets,times*RATE,spec,level,depth,gain)
    norm = np.sqrt((1e-10+power.sum(axis=0))/(1e-10+(power*eq**2).sum(axis=0)))
    _,out = istft(z*eq*norm*10**(db/20),fs=RATE,window=WINDOW,nperseg=SIZE,noverlap=SIZE-HOP)
    active = np.flatnonzero(pcm)
    indices = np.arange(len(pcm))
    fade = np.clip(np.minimum(indices-active[0],active[-1]-indices)/140-.06,0,1)
    y = pcm+(out[:len(pcm)]*32768-pcm)*fade
    y = np.rint(y*min(1,32760/abs(y).max())).astype("<i2")
    if not valid_cut(y):
        raise ValueError(f"Invalid crossings in {unit['file']}")
    return y


def main():
    import argparse
    from pathlib import Path
    import shutil
    from experiments.archive.bank import write_sample
    from experiments.archive.book_cases import audit_bank
    from experiments.archive.speech import read_voice, pcm_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--depth",type=float,default=.85)
    parser.add_argument("--gain",type=float,default=0.)
    args = parser.parse_args()
    bank = read_voice(args.bank)
    before = audit_bank(args.bank,bank,RESERVED)
    if any(u.get("storage_rate",RATE)!=RATE for u in bank["units"]):
        parser.error("Apply transition shaping before sample rate reduction")
    targets = learn_transitions(args.corpus)
    if not targets:
        parser.error("No training transitions")
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"units").mkdir()
    for name in ('bank.json',"phrase-model.json","prosody.json","prosody-midi.npz","pronunciation.dict"):
        if (args.bank/name).is_file():
            shutil.copyfile(args.bank/name,args.output/name)
    for unit in bank["units"]:
        path = unit["file"]
        if "loop" in unit:
            shutil.copyfile(args.bank/path,args.output/path)
            continue
        source = np.asarray(pcm_file(args.bank,path),float)
        y = prepare(source,unit,targets,args.depth,args.gain)
        write_sample(args.output/path,y.tobytes(),unit["key"])
    after = audit_bank(args.output,read_voice(args.output),RESERVED)
    if before != after:
        raise ValueError("Storage requirements changed")
    print(json.dumps(after))


if __name__ == "__main__":
    main()
