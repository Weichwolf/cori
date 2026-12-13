#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test whether a preview of the generated vowel predicts useful BP12 settings."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import freqz

from experiments.archive.bank import RATE
from experiments.archive.measure_bend_spectrum import phone_centres, shape
from experiments.archive.phone_envelope import FILTERS, SIZE, WINDOW
from experiments.archive.speech_filter import coefficients


def collect(run, variant):
    offsets = np.arange(SIZE)-SIZE//2
    for lab in sorted((run/"synth/cori").glob("*--"+variant+".lab")):
        case = lab.name.split("--")[0]
        if not case.startswith("06-"):
            raise ValueError("Use development material only")
        pairs = []
        for name in (case+"--original", lab.stem):
            rate, pcm = wavfile.read(run/"clips"/(name+".wav"))
            if rate != RATE or pcm.ndim != 1:
                raise ValueError("Expected mono audio at bank rate")
            pairs.append((pcm, phone_centres(run/"grids"/(name+".TextGrid"))))
        (ref,left),(gen,right) = pairs
        matcher = SequenceMatcher(None,[v[0] for v in left],[v[0] for v in right],autojunk=False)
        for i,j,n in matcher.get_matching_blocks():
            for k in range(n):
                label,a,da = left[i+k]
                _,b,db = right[j+k]
                if min(da,db)<.060 or min(a,len(ref)-a,b,len(gen)-b)<=SIZE//2:
                    continue
                power = abs(np.fft.rfft(gen[b+offsets]*WINDOW)/(32768*SIZE/2))**2
                yield case,label,shape(ref,[a])[0],power


def profiles(power):
    bands = 10*np.log10(power@FILTERS.T+1e-9)
    return bands-bands.mean(axis=1,keepdims=True)


def candidates(power):
    yield (0,0,0), profiles(power)
    for cutoff in range(56,125,4):
        for resonance in (0,18,38):
            b,a = coefficients(cutoff,resonance)
            if max(abs(np.roots(a)))>=1:
                continue
            _,h = freqz(b,a,worN=np.linspace(0,np.pi,SIZE//2+1))
            for level in (8,16,32,48):
                yield (cutoff,resonance,level),profiles(power*abs(1+(h-1)*level/128)**2)


def predict(cases, labels, dry, target, penalty):
    """Predict a natural spectrum on each omitted passage from its preview."""
    x = np.column_stack((np.ones(len(dry)),dry/10,
                         (labels[:,None]==np.unique(labels)).astype(float)*2))
    out = np.empty_like(target)
    for case in np.unique(cases):
        test = cases==case
        train = x[~test]
        regularizer = np.eye(train.shape[1])*penalty
        regularizer[0,0] = 0
        fit = np.linalg.solve(train.T@train+regularizer,train.T@target[~test])
        out[test] = x[test]@fit
    return out


def report(run,variant):
    observations = list(collect(run,variant))
    if not observations:
        raise ValueError("Missing matched vowel centres")
    cases,labels,target,power = map(np.array,zip(*observations))
    if len(set(cases))<2:
        raise ValueError("Need multiple passages")
    controls,spectra = map(np.array,zip(*candidates(power)))
    dry = spectra[0]
    print(len(cases),"centres, mean generated minus reference dB",np.mean(dry-target,axis=0).round(1))
    errors = (spectra-target).std(axis=2)
    def compare(name,indices):
        values = errors[indices,np.arange(len(dry))]
        print(name,round(np.median(values),3),round(values.mean(),3),
              int((values<errors[0]).sum()),int((values>errors[0]).sum()))
    compare("baseline",0)
    compare("best fixed",errors.mean(axis=1).argmin())
    compare("oracle",errors.argmin(axis=0))
    for penalty in (1,10,100):
        estimate = predict(cases,labels,dry,target,penalty)
        for amount in (.25,.5,1):
            goal = dry+amount*(estimate-dry)
            indices = np.var(spectra-goal,axis=2).argmin(axis=0)
            compare((penalty,amount),indices)
            if penalty==10 and amount==.5:
                print("cutoff counts",np.unique(controls[indices,0],return_counts=True))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("variant")
    args = cli.parse_args()
    report(args.run,args.variant)
