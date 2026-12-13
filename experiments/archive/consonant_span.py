#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extend stable consonant segments within the unused portion of sample pages."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import HEADER_BYTES, PAGE_BYTES, RATE, sample_bytes, write_sample
from inference.frontend.text import SONORANTS
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import valid_cut
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.retime_regions import edit
from experiments.archive.speech import pcm_file, read_voice


def friction(pcm,rate,first,last,spare):
    """Insert decorrelated noise with the local frication spectrum and level."""
    width = round(.005*rate)
    delta = min(spare,round(.010*rate),(last-first)//3)
    if delta<round(.003*rate) or last-first<3*width:
        return pcm,0
    x = pcm[first:last].astype(float)
    # Exclude transients, closure silence and strong voicing.
    rms = np.array([np.sqrt(np.mean(block**2)) for block in np.array_split(x,4)])
    if min(rms)<100 or max(rms)>2.5*min(rms) or np.max(abs(x))>6*np.mean(rms):
        return pcm,0
    spectrum = np.fft.rfft(x*np.hanning(len(x)))
    power = abs(spectrum)**2
    if power[np.fft.rfftfreq(len(x),1/rate)<2500].sum()>.28*power.sum():
        return pcm,0
    # Phase randomization keeps the short noise extension free of repeated cycles.
    rng = np.random.default_rng(0)
    phase = np.exp(2j*np.pi*rng.random(len(spectrum)))
    y = np.fft.irfft(abs(spectrum)*phase,n=len(x))[:2*width+delta]
    y *= np.mean(rms)/np.sqrt(np.mean(y**2))
    a = (first+last)//2
    theta = np.linspace(0,np.pi/2,width)
    y[:width] = y[:width]*np.sin(theta)+pcm[a-width:a]*np.cos(theta)
    y[-width:] = y[-width:]*np.cos(theta)+pcm[a:a+width]*np.sin(theta)
    if np.max(abs(y))>32767:
        return pcm,0
    return np.concatenate((pcm[:a-width],np.rint(y).astype("<i2"),pcm[a+width:])),delta


def closure(pcm,rate,first,last,spare):
    """Stretch only a quiet portion of a stop, leaving the release untouched."""
    width = round(.010*rate)
    delta = min(spare,width)
    if delta<round(.003*rate) or last-first<width:
        return pcm,0
    power = np.r_[0.,np.cumsum(pcm[first:last].astype(float)**2)]
    energy = power[width:]-power[:-width]
    a = first+int(np.argmin(energy))
    x = pcm[a:a+width].astype(float)
    if np.mean(x*x)>300**2 or np.max(abs(x))>900:
        return pcm,0
    # Smooth time mapping with unit slope at both ends preserves the join.
    t = np.linspace(0,1,width+delta)
    position = t*(width+delta-1)-delta*t*t*(3-2*t)
    y = np.rint(np.interp(position,np.arange(width),x)).astype("<i2")
    return np.concatenate((pcm[:a],y,pcm[a+width:])),delta


def extend(pcm,unit,mode="voiced"):
    if unit.get("loop") or unit.get("inhale") or unit.get("nucleus"):
        return unit,pcm,None
    rate = unit.get("storage_rate",RATE)
    step = RATE//rate
    spare = (unit["storage_bytes"]-PAGE_BYTES-HEADER_BYTES)//2-len(pcm)
    if spare<round(.003*rate):
        return unit,pcm,None
    marks = [unit["start"],*[unit["start"]+p for p in unit.get("anchors",())],unit["stop"]]
    pitches = [unit["pitch_start"],*unit.get("pitch_anchors",()),unit["pitch_end"]]
    if len(marks)!=len(pitches) or len(marks)!=len(unit["phones"]):
        return unit,pcm,None
    best = None
    for i,(label,pos,pitch) in enumerate(zip(unit["phones"],marks,pitches,strict=True)):
        voiced = mode=="voiced" and label[0] in SONORANTS and pitch
        noise = mode=="noise" and label in ("s","z","ʃ","ʒ","f","θ") and not pitch
        stop = mode=="closure" and label in ("p","t","k","b","d","ɡ") and not pitch
        if not (voiced or noise or stop):
            continue
        # Stay close to the labelled centre and keep both outer fades unchanged.
        span = round(.022*RATE)
        left = min(span,round((pos-marks[i-1])*.42)) if i else 0
        right = min(span,round((marks[i+1]-pos)*.42)) if i+1<len(marks) else 0
        if noise or stop:
            stretch = friction if noise else closure
            result,delta = stretch(pcm,rate,round((pos-left)/step),round((pos+right)/step),spare)
            if delta and (best is None or delta>best[0]):
                best = delta,i,label,result
            continue
        period = rate/pitch
        cycles = min(2,int((spare+.5)/period))
        if cycles<1:
            continue
        result,delta = edit(pcm,rate,round((pos-left)/step),round((pos+right)/step),
                            round(cycles*period))
        if not 0<delta<=spare or abs(delta/period-cycles)>.2:
            continue
        if best is None or delta>best[0]:
            best = delta,i,label,result
    if best is None:
        return unit,pcm,None
    delta,i,label,result = best
    change = delta*step
    updated = dict(unit,frames=unit["frames"]+change,stop=unit["stop"]+change)
    if unit.get("anchors"):
        updated["anchors"] = [v+(change if j>i else change//2 if j==i else 0)
                              for j,v in enumerate(unit["anchors"],1)]
    prefix = unit["start"]//step
    suffix = (unit["stop"]+step-1)//step
    if (not np.array_equal(pcm[:prefix],result[:prefix])
            or not np.array_equal(pcm[suffix:],result[suffix+delta:])):
        raise ValueError("Changed a sample fade outside the anchor interval")
    if not valid_cut(result) or sample_bytes(len(result))!=unit["storage_bytes"]:
        raise ValueError("Unexpected PCM bounds or page allocation")
    return updated,result,label


def build(source,output,mode):
    before = audit_bank(source,read_voice(source),RESERVED)
    bank = json.loads((source/'bank.json').read_bytes())
    output.mkdir()
    (output/"units").mkdir()
    for path in source.iterdir():
        if path.is_file() and path.name!='bank.json':
            shutil.copyfile(path,output/path.name)
    changes = Counter()
    extra = 0
    pcm_bytes = 0
    for i,u in enumerate(bank["units"]):
        path = u["file"]
        rate = u.get("storage_rate",RATE)
        pcm = np.asarray(pcm_file(source,path,raw=True,expected_rate=rate))
        updated,result,label = extend(pcm,u,mode)
        pcm_bytes += result.nbytes
        if label is None:
            shutil.copyfile(source/path,output/path)
        else:
            bank["units"][i] = updated
            changes[label] += 1
            extra += updated["frames"]-u["frames"]
            write_sample(output/path,result.tobytes(),u["key"],rate)
    bank["pcm_bytes"] = pcm_bytes
    (output/'bank.json').write_text(json.dumps(bank,ensure_ascii=False,separators=(",",":")))
    after = audit_bank(output,read_voice(output),RESERVED)
    if before["sample_page_bytes"]!=after["sample_page_bytes"]:
        raise ValueError("Inconsistent sample page count")
    print(changes,extra/RATE,"seconds",after["max_playback_bytes"],"bytes")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--mode",choices=("voiced","noise","closure"),default="voiced")
    args = parser.parse_args()
    build(args.source,args.output,args.mode)
