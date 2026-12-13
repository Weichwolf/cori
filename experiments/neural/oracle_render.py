#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Ablate recorded word prosody on training passages only. Never a reader."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.oracle_data import panel, WORK
from experiments.neural.response_mel import original
from experiments.neural.predicted_clock import word_clock, voiced_targets
from experiments.neural.transition_playback import load_network, vocoder, texture, blend, write_pcm, RATE, STEP
from experiments.neural.relative_levels import levels
from inference.models.control_frames import expand
from inference.models.reading_relative import envelope, smooth_gain

MODES = ("base", "level", "pitch", "pitch_level", "time", "time_level", "time_pitch", "all")


def target(record):
    name, group, _, _ = record
    words, speech, hz = original(name, group)
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
        wave = data["x"][group[0][0]*160:group[-1][1]*160]
    return words, speech, hz, wave


def allocate(counts, length):
    """Keep every phone audible while matching word length to a whole hop."""
    size = max(2*len(counts), round(length))
    ideal = counts*(size/counts.sum())
    out = np.floor(ideal).astype(int).clip(min=2)
    while out.sum() < size:
        out[np.argmax(ideal-out)] += 1
    while out.sum() > size:
        out[np.argmax(np.where(out > 2, out-ideal, -np.inf))] -= 1
    return out


def retime(frames, silence, duration):
    starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    old = np.diff(np.r_[starts, len(frames)])
    phones = frames[starts, :-3]
    words = phones[:, 7].astype(int).cumsum()-1
    if words[-1]+1 != len(duration):
        raise ValueError("Word count mismatch")
    counts = old.copy()
    for i, seconds in enumerate(duration):
        mask = (words == i) & (phones[:, 2] != silence)
        counts[mask] = allocate(old[mask], seconds*RATE/STEP)
    x = expand(phones, counts)
    pos = ((x[:, -1]+1)*.5*np.repeat(old, counts)-.5).clip(0, np.repeat(old-1, counts))
    shift = np.interp(np.repeat(starts, counts)+pos, np.arange(len(frames)), frames[:, -3])
    return np.column_stack([x[:, :-2], shift, x[:, -2:]]).astype(np.float32)


def transplant(frames, silence, reference, pitch, prob):
    words = word_clock(frames)
    active = (frames[:, 2] != silence) & (prob > .5)
    ids, speech, hz, _ = reference
    tone = voiced_targets(words, active, ids, hz*speech)
    delta = np.where(tone > 0, np.log(tone.clip(min=1)/194)*5-pitch, 0)
    result = frames.copy()
    # Bound octave errors and taper unvoiced edges.
    result[:, -3] += np.convolve(delta.clip(-2, 2), [.1, .2, .4, .2, .1], mode="same")
    return result


def set_levels(wave, frames, silence, desired):
    words = word_clock(frames)
    active = frames[:, 2] != silence
    delta = desired-levels(wave, words, active, STEP, len(desired))
    db = (delta-np.median(delta)).clip(-10, 10)
    values = np.where(active & (words >= 0), db[words], 0.)
    return wave*smooth_gain(np.repeat(values, STEP), "cpu").numpy()


@torch.inference_mode()
def render(root):
    records = panel()
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    net, decoder = load_network(state).cuda(), vocoder("cuda", state)
    silence = state["vocab"]["#"]
    for mode in (*MODES[1:], "reference"):
        (root/mode).mkdir()
    for index, (key, record) in enumerate(records.items()):
        text = record[2]
        base = np.load(root/"base"/(key+".npy"))
        reference = target(record)
        ids, speech, _, wave = reference
        write_pcm(resample_poly(wave, 441, 320), root/"reference"/(key+".wav"), RATE)
        duration = np.bincount(ids[speech & (ids >= 0)], minlength=len(record[3]))*.01
        desired = levels(wave, ids, speech, 160, len(duration))
        for timed, clock in enumerate((base, retime(base, silence, duration))):
            x = torch.from_numpy(clock)[None].cuda()
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            mel, _, pitch, voice, _ = net(x, valid)
            changed = transplant(clock, silence, reference, pitch[0].cpu().numpy(),
                                 voice[0].sigmoid().cpu().numpy())
            for use_pitch, frames in enumerate((clock, changed)):
                name, louder = MODES[timed*4+use_pitch*2:timed*4+use_pitch*2+2]
                if name == "base":
                    _, audio = wavfile.read(root/name/(key+".wav"))
                    audio = audio.astype(float)/32768
                else:
                    x = torch.from_numpy(frames)[None].cuda()
                    if use_pitch:
                        mel = net(x, valid)[0]
                    audio = blend(decoder(mel), texture(net, text, x, mel))[0]
                    gain = envelope(text, x, state["relative"])
                    audio = (audio*gain if gain is not None else audio).cpu().numpy()
                    write_pcm(audio, root/name/(key+".wav"), RATE)
                    np.save(root/name/(key+".npy"), frames)
                write_pcm(set_levels(audio, frames, silence, desired), root/louder/(key+".wav"), RATE)
        if index%8 == 0:
            print(index, key, flush=True)
    print("complete", len(records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    render(cli.parse_args().root)
