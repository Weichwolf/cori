#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze complete text-only readings with sentence boundaries before scoring."""

import argparse
import io
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_data import panel
from experiments.neural.transition_playback import freeze, WORK, word_clock
from inference.cli import read_lexicon, stream_audio
from inference.playback.reading_stream import write
from inference.models.vocoder import RATE, STEP


def resize_pause(signal, size):
    """Edit the centre of a PCM gap with up to 10 ms of raised-cosine fade."""
    original = len(signal)
    if original == size:
        return signal
    if not original or not size:
        return np.zeros(size, dtype=signal.dtype)
    width = min(round(.010*RATE), min(original, size)//2)
    fade = .5-.5*np.cos(np.linspace(0, np.pi, width))
    if size > original:
        left = original//2
        result = np.zeros(size, dtype=signal.dtype)
        right = left+size-original
        result[:left], result[right:] = signal[:left], signal[left:]
        if width:
            result[left-width:left] = np.rint(signal[left-width:left]*(1-fade))
            result[right:right+width] = np.rint(signal[left:left+width]*fade)
        return result
    left = (size-width)//2
    right = original-(size-left)
    overlap = np.rint(signal[left:left+width]*(1-fade)+signal[right:right+width]*fade)
    return np.concatenate((signal[:left], overlap.astype(signal.dtype), signal[right+width:]))


def retime_pauses(pcm, gain, frames, schedule, silence):
    """Keep the source speech samples, using the scheduled lengths of silent spans."""
    source = np.flatnonzero(frames[:, 2] != silence)
    target = np.flatnonzero(schedule[:, 2] != silence)
    if (not len(source) or frames.shape[1] != schedule.shape[1]
            or pcm.shape != gain.shape or pcm.shape != (len(frames)*STEP,)
            or not np.array_equal(frames[source, 2], schedule[target, 2])
            or not np.array_equal(word_clock(frames)[source], word_clock(schedule)[target])):
        raise ValueError("Pause editing requires the same speech phone and word clock")

    control = schedule.copy()
    control[target] = frames[source]
    audio = np.empty(len(schedule)*STEP, dtype=pcm.dtype)
    envelope = np.empty_like(audio, dtype=gain.dtype)
    audio.reshape(-1, STEP)[target] = pcm.reshape(-1, STEP)[source]
    envelope.reshape(-1, STEP)[target] = gain.reshape(-1, STEP)[source]
    # Key each gap by the number of speech frames before it. This also
    # pairs a gap with a zero-length span when one clock has no pause.
    left = np.r_[-1, source, len(frames)]
    right = np.r_[-1, target, len(schedule)]
    gaps = np.flatnonzero((np.diff(left) > 1) | (np.diff(right) > 1))
    for i in gaps:
        a, b = (left[i]+1)*STEP, left[i+1]*STEP
        start, stop = (right[i]+1)*STEP, right[i+1]*STEP
        length = stop-start
        audio[start:stop] = resize_pause(pcm[a:b], length)
        if b-a == length:
            envelope[start:stop] = gain[a:b]
        elif b > a:
            envelope[start:stop] = np.interp(np.linspace(0, b-a-1, length), np.arange(b-a), gain[a:b])
        else:
            envelope[start:stop] = 1
    return audio, envelope, control


def retimed(root, data, name, source, schedule, silence):
    output = root/name
    output.mkdir()
    for key in data:
        rate, pcm = wavfile.read(root/source/(key+".wav"))
        if rate != RATE or pcm.dtype != np.int16:
            raise ValueError("Expected mono PCM16 on the vocoder clock")
        audio, gain, frames = retime_pauses(
            pcm, np.load(root/source/(key+".gain.npy")),
            np.load(root/source/(key+".npy")), np.load(root/schedule/(key+".npy")), silence)
        wavfile.write(output/(key+".wav"), rate, audio)
        np.save(output/(key+".npy"), frames)
        np.save(output/(key+".gain.npy"), gain)


def streamed(state, data, folder):
    folder.mkdir()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    for key, (_, _, text, flags) in data.items():
        chunks, gains = [], []

        def trace(x, gain):
            chunks.append(x[0].cpu().numpy())
            gains.append(np.ones(x.shape[1]*STEP, np.float32) if gain is None else gain.cpu().numpy())

        audio = stream_audio(io.BytesIO(text.encode()), lex, state, trace=trace)
        write(audio, folder/(key+".wav"))
        frames = np.concatenate(chunks)
        if word_clock(frames)[-1]+1 != len(flags):
            raise ValueError("Word count changed in streaming")
        np.save(folder/(key+".npy"), frames)
        np.save(folder/(key+".gain.npy"), np.concatenate(gains))


def validation():
    return {f"{name}-{part[0][0]}": (name, part, text, flags)
            for name, part, text, flags in panel(False)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--stream", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    data = validation()
    print(len(data), "passages", flush=True)
    for model in args.models:
        render = streamed if args.stream else freeze
        render(torch.load(model/"attention.pt", weights_only=True, map_location="cpu"),
               data, args.output/model.name)
        print("frozen", model, flush=True)
