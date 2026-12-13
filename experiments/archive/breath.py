#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit phone energy targets and express phrase dynamics as channel-wide CC2."""

import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import CHANNEL, RATE
from inference.frontend.text import SILENCE, phone

NEUTRAL = 80
STEP = round(.010*RATE)
HALF = round(.012*RATE)


def levels(samples, centres):
    offsets = np.arange(-HALF,HALF)
    frames = samples[np.clip(centres[:,None]+offsets,0,len(samples)-1)]/32768.
    return 10*np.log10(np.mean(frames**2,axis=1)+1e-10)


def train(corpus):
    from training.corpus.alignment_io import load_pcm, read_tier
    from experiments.archive.phone_envelope import RESERVED, contexts

    cache = {}
    targets = defaultdict(list)
    tracks = set()
    for clip in json.loads((corpus/"clips.json").read_text()):
        track = clip["track"]
        if clip["role"] != "inventory" or track in RESERVED:
            raise ValueError("Reserved recording in breath training set")
        if track > 30:
            continue
        tracks.add(track)
        samples = load_pcm(corpus/"decoded",track,cache)
        parts = read_tier(corpus/"textgrids"/(clip["id"]+".TextGrid"),"phones")
        labels = [phone(label) for a,b,label in parts]
        indices = [i for i,(a,b,_) in enumerate(parts)
                   if labels[i] not in (None,SILENCE) and b-a >= .020]
        if not indices:
            continue
        times = np.array([round((clip["offset_seconds"]+sum(parts[i][:2])/2)*RATE)
                          for i in indices])
        energy = levels(samples,times)
        reference = np.percentile(energy,75)
        for i,db in zip(indices,energy,strict=True):
            if db > -55:
                for key in set(contexts(labels,i)):
                    targets[key].append(db-reference)
    return {"tracks":sorted(tracks),"levels":{key:round(float(np.median(values)),2)
            for key,values in targets.items() if len(values)>=75}}


if __name__ == "__main__":
    from pathlib import Path
    import sys

    Path(sys.argv[2]).write_text(json.dumps(train(Path(sys.argv[1])),ensure_ascii=False,
                                           separators=(",",":"))+"\n")


def apply_control(mix, events):
    """Approximate a linear amplifier with a causal five millisecond ramp."""
    from scipy.ndimage import uniform_filter1d

    control = np.full(len(mix),float(NEUTRAL))
    for (start,value),(stop,_) in zip(events,[*events[1:],(len(mix),0)],strict=True):
        control[start:stop] = value
    width = round(.005*RATE)|1
    gain = uniform_filter1d(control,width,origin=width//2,mode="constant",cval=NEUTRAL)
    return np.rint(mix*(gain/NEUTRAL)).astype(np.int32)


def articulate(score, expression, frame):
    """Analyse the bank's dry MIDI playback, then emit sparse breath messages."""
    from experiments.archive.intonation import mix_bent
    from experiments.archive.midi_speech import play_notes
    from experiments.archive.phone_envelope import contexts

    model = expression.model["breath"]
    dry = play_notes(score["messages"],{"units":list(expression.units.values()),"bend_range":expression.bend_range,"osc_detune":expression.detune})
    mix = mix_bent(dry,expression.load)
    if model.get("vowels"):
        points = sorted((frame(event["at"]+at),db) for event in score["events"]
                        for at,db in event.get("energy_targets",()))
        if points:
            marks,expected = zip(*points)
            accent = expression.model.get("accent",{})
            if accent.get("feedback"):
                from experiments.archive.accent import contrast_groups
                groups = [[(frame(t),pitch,db) for t,pitch,db in group]
                          for group in contrast_groups(score["events"])]
                envelope_control(score,mix,marks,expected,model,groups,accent["feedback"])
            else:
                envelope_control(score,mix,marks,expected,model)
        return mix
    targets = model["levels"]
    labels,marks = [],[]
    for event in score["events"]:
        unit = expression.units[event["file"]]
        start = unit["start"]
        anchors = [start,*[start+x for x in unit.get("anchors",[])],unit["stop"]]
        for i,(label,anchor) in enumerate(zip(unit["phones"],anchors,strict=True)):
            at = frame(event["at"]+anchor)
            if marks and not i and labels[-1]==label and at-marks[-1]<.030*RATE:
                marks[-1] = (marks[-1]+at)//2
            else:
                marks.append(at)
                labels.append(label)
    expected = []
    for i,label in enumerate(labels):
        values = [targets[k] for k in contexts(labels,i) if k in targets]
        expected.append(values[-1] if values else np.nan)
    envelope_control(score,mix,marks,expected,model)
    return mix


def syllable_gain(mix, grid, control, depth):
    """Expand local speech dynamics while keeping the gain neutral in pauses."""
    from scipy.signal import butter, sosfilt

    if not np.isfinite(depth) or not 0<=depth<=1:
        raise ValueError("Expected syllable depth between zero and one")
    if depth==0 or not np.any(mix):
        return np.zeros(len(grid))
    # Track the vowel band separately so that fricatives cannot open the gain.
    body = sosfilt(butter(3,1600,fs=RATE,output="sos"),mix)
    low = levels(body,grid)
    full = levels(mix,grid)
    voice = np.clip((low-full+10)/7,0.,1.)
    energy = full+control
    # Compare each syllable with surrounding speech. Normalize by the local
    # activity to avoid an artificial attack after silence.
    reference = np.percentile(energy,65)
    active = np.clip((energy-reference+24)/12,0.,1.)
    mass = gaussian_filter1d(active,16.)
    centre = gaussian_filter1d(active*energy,16.)/np.maximum(mass,1e-6)
    diff = np.clip(energy-centre,-10.,10.)
    change = depth*gaussian_filter1d(active*voice*diff,.9)
    return np.clip(change,-4.,3.)*active*voice


def envelope_control(score,mix,marks,expected,model,groups=None,gain=0.):
    """Convert relative dB targets into a bounded controller curve."""
    measured = levels(mix,np.asarray(marks))
    delta = np.asarray(expected)-measured
    valid = np.isfinite(delta) & (measured > -54)
    if not valid.any():
        return
    offset = np.median(delta[valid])
    correction = np.where(valid,np.clip(delta-offset,-6,6),0.)
    grid = np.arange(0,len(mix),STEP)
    if model.get("vowels"):
        # Do not carry vowel gain across long unvoiced regions or pauses.
        points = list(zip(marks,correction,strict=True))
        for left,right in zip(marks,marks[1:]):
            if right-left>.15*RATE:
                points.extend([(left+.065*RATE,0.),(right-.065*RATE,0.)])
        points.extend([(marks[0]-.06*RATE,0.),(marks[-1]+.06*RATE,0.)])
        marks,correction = np.asarray(points).T
    order = np.argsort(marks)
    envelope = np.interp(grid,np.asarray(marks)[order],correction[order],left=0,right=0)
    smooth = gaussian_filter1d(envelope,1.6)*model.get("strength",.55)
    if groups:
        from experiments.archive.accent import feedback
        current = levels(mix,grid)
        estimate = np.where(current>-54,current+smooth,np.nan)
        smooth += gain*feedback(groups,grid,estimate,2,3.)
    if depth := model.get("syllable_depth"):
        smooth += syllable_gain(mix,grid,smooth,depth)
    values = np.rint(NEUTRAL*10**(smooth/20)).clip(1,127).astype(int)
    changes = [(0,[0xb0|CHANNEL,2,NEUTRAL])]
    for t,v in zip(grid,values,strict=True):
        if v != changes[-1][1][2]:
            changes.append((int(t),[0xb0|CHANNEL,2,int(v)]))
    if changes[-1][1][2] != NEUTRAL:
        changes.append((len(mix),[0xb0|CHANNEL,2,NEUTRAL]))
    score["messages"] = sorted(changes+score["messages"],key=lambda event:event[0])


def cc_tables(depth,contrast):
    """Scale existing CC2 and CC53 gestures without changing wire timing."""
    if not (isinstance(depth,int) and isinstance(contrast,int)
            and 0<=depth<=127 and 0<=contrast<=200):
        raise ValueError("Invalid MIDI scaling")
    return {2:[min(127,max(1,round(NEUTRAL+(i-NEUTRAL)*contrast/100))) if i else 0
               for i in range(128)],
            53:[min(127,round(i*depth/8)) for i in range(128)]}


def scale_controllers(messages,params):
    lookup = cc_tables(*params)
    for _,m in messages:
        if m[0]&240==176 and m[1] in lookup:
            m[2] = lookup[m[1]][m[2]]
