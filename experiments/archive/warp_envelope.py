# SPDX-License-Identifier: GPL-3.0-only
"""Fit static sample EQ over a distribution of MIDI playback speeds."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft,istft

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.expressive_midi import HOP
from experiments.archive.phone_envelope import FILTERS, KNOTS, mel

# Both storage rates have the same STFT bin spacing. Include the upper
# guard band needed when playing down by three semitones.
BINS = 249
STEPS = np.arange(-300,301,25)


def warped_filters():
    frequencies = np.arange(BINS)*(RATE/1024)
    bins = mel(np.exp2(STEPS[:,None,None]/1200)*frequencies)
    lo,mid,hi = (k[:,None] for k in (KNOTS[:-2],KNOTS[1:-1],KNOTS[2:]))
    return np.maximum(0,np.minimum((bins-lo)/(mid-lo),(hi-bins)/(hi-mid)))


def histogram(curves,times):
    """Interpolate pitch onto sample time and add neutral prior observations."""
    x = times*RATE/HOP
    i = np.minimum(x.astype(int),curves.shape[1]-1)
    j = np.minimum(i+1,curves.shape[1]-1)
    cents = curves[:,i]+(curves[:,j]-curves[:,i])*(x-i)
    bins = np.rint((cents-STEPS[0])/25).astype(int).clip(0,len(STEPS)-1)
    counts = np.zeros((len(times),len(STEPS)))
    np.add.at(counts,(np.arange(len(times)),bins),1)
    counts[:,len(STEPS)//2] += 2
    return counts/counts.sum(1,keepdims=True)


def optimize(power,distribution,device="cuda"):
    """Match the neutral spectral envelope across speeds, keeping EQ smooth."""
    import torch

    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    weights = tensor(distribution)
    filters = tensor(warped_filters()).flatten(0,1)
    basis = tensor(FILTERS[:,:BINS])
    blur = tensor(gaussian_filter1d(np.eye(len(FILTERS)),1.,axis=1))
    gains = torch.zeros((len(power),len(FILTERS)),device=device,requires_grad=True)
    x = tensor(power)
    optimizer = torch.optim.Adam([gains],lr=.65)
    for step in range(33):
        eq = gains@basis
        adjusted = x*torch.exp(eq*(np.log(10)/10))
        bands = (adjusted@filters.T).view(len(x),len(STEPS),-1)
        db = 10*torch.log10(bands+1.e-10)
        shape = (db-db.mean(2,keepdim=True))@blur
        if step==0:
            target = shape[:,len(STEPS)//2:len(STEPS)//2+1].detach().clone()
        distance = ((shape-target)**2).mean(2)
        fit = (distance*weights).sum()
        if step==0:
            start = float(fit.detach())
        if step==32:
            break
        loss = fit+.15*gains.square().mean(1).sum()+.20*gains.diff(dim=1).square().mean(1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            gains.clamp_(-8.,8.)
    return gains.detach().cpu().numpy(),start,float(fit.detach())


def apply(pcm,rate,z,gains,depth):
    """Preserve phase, per-frame power and the original cut points."""
    size = 1024*rate//RATE
    smooth = gaussian_filter1d(gains,1.8,axis=0)
    eq = 10**(depth*(smooth@FILTERS[:,:z.shape[0]]).T/20)
    power = abs(z)**2
    norm = np.sqrt((power.sum(0)+1.e-10)/((power*eq**2).sum(0)+1.e-10))
    _,y = istft(z*eq*norm,fs=rate,nperseg=size,noverlap=7*size//8)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    t = np.arange(len(pcm))
    fade = np.clip(np.minimum(t-first,last-t)/(.003*rate)-.08,0,1)
    result = pcm+(y[:len(pcm)]*32768-pcm)*fade
    result = np.rint(result*min(1.,32760/abs(result).max())).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Invalid crossing after speed preparation")
    return result


def fit(entries,requests,depth):
    import torch

    print("Optimizing",len(requests),"samples on",torch.cuda.get_device_name(),flush=True)
    batch = []
    frames = 0
    stats = np.zeros(3)
    last = max(requests)
    for index in sorted(requests):
        u,pcm = entries[index]
        rate = u.get("storage_rate",RATE)
        size = 1024*rate//RATE
        x = np.pad(pcm.astype(float)/32768,(0,max(0,size-len(pcm))))
        _,times,z = stft(x,fs=rate,nperseg=size,noverlap=7*size//8)
        distribution = histogram(requests[index],times)
        batch.append((index,rate,z,distribution))
        frames += len(times)
        if frames>=4096 or index==last:
            eq,before,after = optimize(np.vstack([abs(v[:BINS].T)**2 for _,_,v,_ in batch]),
                                     np.vstack([d for _,_,_,d in batch]))
            stats += frames,before,after
            offset = 0
            for k,r,v,d in batch:
                unit,raw = entries[k]
                entries[k] = unit,apply(raw,r,v,eq[offset:offset+len(d)],depth)
                offset += len(d)
            batch = []
            frames = 0
    print("Frames and surrogate RMS dB",int(stats[0]),np.sqrt(stats[1:]/stats[0]))
