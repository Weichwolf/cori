#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Align audible comparisons to identical words in Cori's audiobook."""

import argparse
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path
import statistics

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, resample_poly, stft

from experiments.archive.bank import RATE
from training.corpus.alignment_io import read_tier

ANALYSIS_RATE = 16000
FRAME = 400
HOP = 160
FREQUENCY_BANDS = 26
TIMELINE_POINTS = 12
WORD_WINDOWS = ("onset", "body", "release")
V1_TARGETS = {
    "median_mel_spectral_distance_db": 6.0,
    "median_voiced_pitch_error_cents": 150.0,
    "median_absolute_word_duration_error_ms": 25.0,
}
STRETCH_TARGETS = {
    "median_mel_spectral_distance_db": 5.0,
    "median_voiced_pitch_error_cents": 120.0,
    "median_absolute_word_duration_error_ms": 25.0,
}


def audio(path):
    rate, samples = wavfile.read(path)
    signal = samples.astype(np.float64)
    if samples.dtype.kind == "i":
        signal /= 2**(samples.itemsize*8-1)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if rate != RATE:
        raise ValueError(f"Expected 44.1 kHz audio from qualification: {path}")
    return signal


def words(path):
    return [(start, stop, label) for start, stop, label in read_tier(path,"words")
            if label and not label.startswith("<") and stop-start >= .015]


def slice_audio(signal, start, end):
    return signal[round(RATE*start):round(RATE*end)]


def rms(signal):
    return float(np.sqrt(np.mean(signal**2))) if len(signal) else 0.0


def amplitude_db(value):
    return float(20*np.log10(max(1e-5,value)))


def comparison_audio(reference, generated, ref_words, gen_words):
    def speech_rms(signal, marks):
        return rms(np.concatenate([slice_audio(signal,start,end) for start,end,_ in marks]))

    reference_rms = speech_rms(reference,ref_words)
    level_difference = amplitude_db(speech_rms(generated,gen_words))-amplitude_db(reference_rms)
    generated = generated * 10**(-level_difference/20)
    scale = min(.08/max(.002,reference_rms),
                .89/max(.001,np.max(np.abs(reference)),np.max(np.abs(generated))))
    return reference*scale,generated*scale,level_difference


def word_levels(signal):
    marks = np.rint(len(signal)*np.array([0,.2,.8,1])).astype(int)
    return np.array([amplitude_db(rms(signal[start:end]))
                     for start,end in zip(marks[:-1],marks[1:],strict=True)])


def impulses(signal):
    """Flag isolated high-frequency energy for listening review."""
    context = round(.002*RATE)
    guard = round(.0004*RATE)
    pad = context+guard+2
    edge = np.abs(np.diff(np.pad(signal,pad),n=2))
    power = np.r_[0,np.cumsum(edge**2)]
    indices = np.arange(pad-2,pad+len(signal))
    before = power[indices-guard]-power[indices-guard-context]
    after = power[indices+guard+context]-power[indices+guard]
    surrounding = np.sqrt(np.maximum(0,np.maximum(before,after))/context)
    distinct = edge[indices]/np.maximum(surrounding,.0003)
    flagged = np.flatnonzero((distinct>=10)&(edge[indices]>=.012))
    if not len(flagged):
        return []
    groups = np.split(flagged,np.flatnonzero(np.diff(flagged)>context)+1)
    peaks = [group[np.argmax(distinct[group])] for group in groups]
    times = np.maximum(0,indices[peaks]+1-pad)/RATE
    repeated = np.zeros(len(peaks),dtype=bool)
    periods = np.diff(times)
    for index in range(len(periods)-2):
        span = periods[index:index+3]
        if .0025<=span.min() and span.max()<=.01 and span.max()<=span.min()*1.15:
            repeated[index:index+4] = True
    return [{"time_seconds":round(float(time),5),
             "above_context_db":round(amplitude_db(distinct[peak]),2),
             "repeats_at_voice_period":bool(recurrence)}
            for time,peak,recurrence in zip(times,peaks,repeated,strict=True)]


def spectral_measure(samples):
    mono = resample_poly(samples,160,441)
    if len(mono) < FRAME:
        mono = np.pad(mono,(0,FRAME-len(mono)))
    frequency, time, spectrum = stft(mono,ANALYSIS_RATE,nperseg=FRAME,
                                      noverlap=FRAME-HOP,nfft=512)
    # Constant-spacing triangular filters in mel space. Removing each frame's
    # mean level makes this metric insensitive to the audition gain.
    mel = lambda hz: 2595*np.log10(1+hz/700)
    bands = np.linspace(mel(170),mel(7300),FREQUENCY_BANDS+2)
    bins = mel(frequency)
    weights = np.array([np.maximum(0,np.minimum((bins-lo)/(mid-lo),(hi-bins)/(hi-mid)))
                        for lo,mid,hi in zip(bands,bands[1:],bands[2:])])
    values = 10*np.log10(np.maximum(1e-9, weights @ (np.abs(spectrum)**2)))
    values -= np.mean(values,axis=0,keepdims=True)
    domain = np.linspace(0,1,len(time))
    positions = np.linspace(.05,.95,TIMELINE_POINTS)
    mel_timeline = np.array([np.interp(positions,domain,band) for band in values])
    pitches = []
    threshold = max(np.max(np.abs(mono))*.022,.00005)
    for position in positions:
        begin = max(0,min(len(mono)-FRAME,round(position*len(mono))-FRAME//2))
        window = mono[begin:begin+FRAME].copy()
        window -= np.mean(window)
        if np.sqrt(np.mean(window**2)) < threshold:
            pitches.append(np.nan)
            continue
        corr = correlate(window,window,method="direct")[FRAME-1:]
        minima,maxima = ANALYSIS_RATE//405,ANALYSIS_RATE//105
        candidates = np.flatnonzero((corr[minima:maxima]>corr[minima-1:maxima-1])
                                  & (corr[minima:maxima]>=corr[minima+1:maxima+1]))+minima
        if not len(candidates):
            pitches.append(np.nan)
            continue
        local = corr[candidates]/corr[0]
        good = candidates[local>=max(.58,.91*max(local))]
        pitches.append(ANALYSIS_RATE/good[0] if len(good) else np.nan)
    return mel_timeline,np.array(pitches)


def compare_words(reference, synthesized, ref_words, synth_words, case, variant,
                  level_difference=0.0):
    matcher = SequenceMatcher(None,[label for _,_,label in ref_words],
                             [label for _,_,label in synth_words],autojunk=False)
    baseline_shift = (synth_words[0][0]-ref_words[0][0]) if ref_words and synth_words else 0
    previous = None
    output = []
    pitch_errors = []
    reference_voiced_frames = 0
    reference_measures = [spectral_measure(slice_audio(reference,a,b)) for a,b,_ in ref_words]
    for _,ref_pitch in reference_measures:
        reference_voiced_frames += int(np.count_nonzero(np.isfinite(ref_pitch)))
    for i,j,count in matcher.get_matching_blocks():
        for offset in range(count):
            a,b,label = ref_words[i+offset]
            c,d,_ = synth_words[j+offset]
            ref_mel,ref_pitch = reference_measures[i+offset]
            original_word = slice_audio(reference,a,b)
            generated_word = slice_audio(synthesized,c,d)
            gen_mel,gen_pitch = spectral_measure(generated_word)
            voiced = np.isfinite(ref_pitch)&np.isfinite(gen_pitch)
            cents = 1200 * np.log2(gen_pitch[voiced]/ref_pitch[voiced])
            pitch_errors.extend(np.abs(cents).tolist())
            distance = rms(ref_mel-gen_mel)
            levels = word_levels(generated_word)-word_levels(original_word)-level_difference
            gap = None
            reference_gap = None
            generated_gap = None
            if previous and previous[0]+1==i+offset and previous[1]+1==j+offset:
                reference_gap=1000*(a-previous[2])
                generated_gap=1000*(c-previous[3])
                gap=generated_gap-reference_gap
            output.append({"case":case,"variant":variant,"word":label,"index":i+offset,
                           "original_start":a,"original_end":b,
                           "generated_start":c,"generated_end":d,
                           "duration_difference_ms":round(1000*((d-c)-(b-a)),2),
                           "onset_difference_ms":round(1000*(c-a-baseline_shift),2),
                           "reference_gap_ms":round(reference_gap,2) if reference_gap is not None else None,
                           "generated_gap_ms":round(generated_gap,2) if generated_gap is not None else None,
                           "gap_difference_ms":round(gap,2) if gap is not None else None,
                           "spectral_distance_db":round(distance,3),
                           **{f"{name}_level_error_db":round(float(value),2)
                              for name,value in zip(WORD_WINDOWS,levels,strict=True)},
                           "original_pitch_hz":round(float(np.median(ref_pitch[voiced])),3)
                           if len(cents) else None,
                           "generated_pitch_hz":round(float(np.median(gen_pitch[voiced])),3)
                           if len(cents) else None,
                           "pitch_error_cents":round(float(np.median(np.abs(cents))),2)
                           if len(cents) else None,
                           "voiced_comparison_frames":int(np.count_nonzero(voiced))})
            previous=(i+offset,j+offset,b,d)
    return output,pitch_errors,reference_voiced_frames


def audition(reference, generated, rows, output):
    # Compare natural phrases without time-warping either signal. Level-match
    # active audio for audition while leaving timing in each take intact.
    sections = []
    for first in range(0,len(rows),6):
        parts=rows[first:first+6]
        if not parts:
            continue
        for signal,prefix in ((reference,"original"),(generated,"generated")):
            section=slice_audio(signal,max(0,parts[0][f"{prefix}_start"]-.018),
                                min(len(signal)/RATE,parts[-1][f"{prefix}_end"]+.018)).copy()
            smoothing=min(round(.004*RATE),len(section)//2)
            if smoothing:
                edge=np.linspace(0,1,smoothing)
                section[:smoothing]*=edge
                section[-smoothing:]*=edge[::-1]
            sections.append(section)
            sections.append(np.zeros(round(.35*RATE)))
        sections.append(np.zeros(round(.20*RATE)))
    result=np.concatenate(sections)
    wavfile.write(output,RATE,np.rint(result*32767).astype("<i2"))


def audition_full(reference, generated, output):
    joined=np.concatenate((reference,np.zeros(round(.5*RATE)),generated))
    wavfile.write(output,RATE,np.rint(joined*32767).astype("<i2"))


def word_melody(rows):
    """Pool centered log pitches without introducing jumps between passages."""
    passages = {}
    for row in rows:
        if row["original_pitch_hz"] is not None and row["generated_pitch_hz"] is not None:
            passages.setdefault(row["case"], []).append(
                (row["original_pitch_hz"], row["generated_pitch_hz"])
            )
    centered = []
    for pairs in passages.values():
        if len(pairs) < 2:
            continue
        cents = 1200*np.log2(np.asarray(pairs))
        centered.append(cents-cents.mean(axis=0))
    if not centered:
        return {"words": 0, "passages": 0, "correlation": None}
    pitches = np.concatenate(centered)
    spread = pitches.std(axis=0)
    correlation = float(np.corrcoef(pitches.T)[0,1]) if np.all(spread > 1e-8) else None
    return {"words": len(pitches), "passages": len(centered),
            "original_sd_cents": round(float(spread[0]), 2),
            "generated_sd_cents": round(float(spread[1]), 2),
            "correlation": round(correlation, 4) if correlation is not None else None}


def summarize(rows, expected, pitch_errors, reference_voiced_frames):
    median=lambda values: round(statistics.median(values),2) if values else None
    pitch=[row["pitch_error_cents"] for row in rows if row["pitch_error_cents"] is not None]
    gaps=[row["gap_difference_ms"] for row in rows if row["gap_difference_ms"] is not None]
    signed_durations = [row["duration_difference_ms"] for row in rows]
    durations = [abs(duration) for duration in signed_durations]
    original_time = sum(row["original_end"]-row["original_start"] for row in rows)
    generated_time = sum(row["generated_end"]-row["generated_start"] for row in rows)
    spectrum=[row["spectral_distance_db"] for row in rows]
    percentile=lambda values: round(float(np.percentile(values,90)),2)
    return {"matched_words":len(rows),"reference_words":expected,
            "matched_word_duration_ratio":round(generated_time/original_time,4),
            "median_signed_word_duration_error_ms":median(signed_durations),
            "median_absolute_word_duration_error_ms":median(durations),
            "median_mel_spectral_distance_db":median(spectrum),
            "median_voiced_pitch_error_cents":median(pitch_errors),
            "median_word_pitch_error_cents":median(pitch),
            "p90_mel_spectral_distance_db":percentile(spectrum),
            "p90_absolute_word_duration_error_ms":percentile(durations),
            "median_absolute_word_window_level_error_db":{
                name:median([abs(row[f"{name}_level_error_db"]) for row in rows])
                for name in WORD_WINDOWS},
            "word_melody":word_melody(rows),
            "voiced_words":len(pitch),
            "comparable_voiced_frames":len(pitch_errors),
            "reference_voiced_frames":reference_voiced_frames,
            "voiced_coverage":round(len(pitch_errors)/reference_voiced_frames,4)
            if reference_voiced_frames else None,
            "gaps_extended_by_over_35ms":sum(value>35 for value in gaps),
            "new_gaps_over_35ms":sum(row["reference_gap_ms"] is not None
                                   and row["reference_gap_ms"]<=35<row["generated_gap_ms"]
                                   for row in rows),
            "largest_added_gaps":sorted((row for row in rows if row["gap_difference_ms"] is not None
                                        and row["gap_difference_ms"]>35),
                                        key=lambda row:-row["gap_difference_ms"])[:5],
            "largest_word_duration_errors":sorted(rows,key=lambda row:
                 abs(row["duration_difference_ms"]),reverse=True)[:5]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips",type=Path)
    parser.add_argument("grids",type=Path)
    parser.add_argument("output",type=Path)
    options=parser.parse_args()
    grids={path.stem:path for path in options.grids.rglob("*.TextGrid")}
    options.output.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    aggregate={}
    report={}
    for reference in sorted(options.clips.rglob("*--original.wav")):
        case=reference.stem.removesuffix("--original")
        ref_words=words(grids[reference.stem])
        signal=audio(reference)
        for generated in sorted(reference.parent.glob(f"{case}--*.wav")):
            if generated==reference:
                continue
            variant=generated.stem.split("--",1)[1]
            rendered=audio(generated)
            gen_words=words(grids[generated.stem])
            if not ref_words or not gen_words:
                raise ValueError(f"No words in aligned comparison for {generated}")
            original_audition,generated_audition,level_difference=comparison_audio(
                signal,rendered,ref_words,gen_words)
            matches,pitch_errors,voiced_reference=compare_words(
                signal,rendered,ref_words,gen_words,case,variant,level_difference)
            if not matches:
                raise ValueError(f"No aligned comparable words in {generated}")
            key=f"{case}--{variant}"
            report[key]=summarize(matches,len(ref_words),pitch_errors,voiced_reference)
            report[key]["raw_level_difference_db"]=round(level_difference,2)
            report[key]["isolated_impulses"]={"original":impulses(original_audition),
                                               "generated":impulses(generated_audition)}
            totals=aggregate.setdefault(variant,{"rows":[],"words":0,"errors":[],"voiced":0})
            totals["rows"].extend(matches)
            totals["words"]+=len(ref_words)
            totals["errors"].extend(pitch_errors)
            totals["voiced"]+=voiced_reference
            all_rows.extend(matches)
            audition_full(original_audition,generated_audition,options.output/f"{key}--ab.wav")
            audition(original_audition,generated_audition,matches,options.output/f"{key}--phrases-ab.wav")
            print(key, {key:value for key,value in report[key].items()
                        if key not in ("largest_word_duration_errors","largest_added_gaps",
                                       "isolated_impulses")},flush=True)
    if not all_rows:
        raise ValueError("No original/generated pairs")
    medians={key:summarize(data["rows"],data["words"],data["errors"],data["voiced"])
             for key,data in aggregate.items()}
    (options.output/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    (options.output/"aggregate.json").write_text(json.dumps(medians,indent=2)+"\n")
    checks = {}
    for variant, results in medians.items():
        checks[variant] = {
            metric: {"measured": results[metric], "maximum": maximum,
                     "within_target": results[metric] is not None and results[metric] <= maximum,
                     "stretch_maximum": STRETCH_TARGETS[metric],
                     "within_stretch_target": (results[metric] is not None
                                               and results[metric]<=STRETCH_TARGETS[metric])}
            for metric, maximum in V1_TARGETS.items()
        }
    (options.output/"v1-targets.json").write_text(json.dumps(checks,indent=2)+"\n")
    with (options.output/"words.csv").open("w",newline="") as linked:
        table=csv.DictWriter(linked,list(all_rows[0]))
        table.writeheader()
        table.writerows(all_rows)


if __name__=="__main__":
    main()
