# SPDX-License-Identifier: GPL-3.0-only
"""Apply text-predicted pauses to a stream of PCM16 without resynthesizing speech."""

from itertools import chain

import numpy as np
import torch
from torch.nn.functional import interpolate

from inference.models import reading_turns
from inference.models.reading_dialogue import quoted
from inference.models.vocoder import RATE, STEP
from inference.playback.reading_stream import TERMINAL

PCM_FRAME = 2*STEP
DECAY = 6


def resize_pause(signal, size, *, quiet=False):
    """Edit a PCM gap with up to 10 ms of raised-cosine fade."""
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
    if quiet and width:
        # Retain at least 30 ms on either side where possible. Minimize
        # energy removed, including both sides of the crossfade.
        margin = min(round(.03*RATE), left)
        energy = np.r_[0., np.cumsum(signal.astype(float)**2)]
        span = original-size+width
        cost = energy[span:]-energy[:-span]
        candidates = cost[margin:len(cost)-margin]
        if cost[left] > candidates.min():
            left = margin+int(candidates.argmin())
    right = original-(size-left)
    overlap = np.rint(signal[left:left+width]*(1-fade)+signal[right:right+width]*fade)
    return np.concatenate((signal[:left], overlap.astype(signal.dtype), signal[right+width:]))


class PcmCursor:
    """Split vocoder blocks at control frame boundaries."""

    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.pending = b""

    def take(self, frames):
        if frames < 0:
            raise ValueError("Pause edits must be ordered within the stream")
        remaining = frames*PCM_FRAME
        while remaining:
            if not self.pending:
                self.pending = next(self.blocks, None)
                if not self.pending:
                    raise ValueError("PCM ended before the pause clock")
            piece, self.pending = self.pending[:remaining], self.pending[remaining:]
            remaining -= len(piece)
            yield piece


def annotations(x, gain, edits):
    """Follow PCM timing while keeping every spoken frame and gain sample."""
    if not edits:
        return x, gain
    frames, envelopes = [], []
    last = 0
    for start, stop, length in edits:
        frames.append(x[:, last:start])
        if gain is not None:
            envelopes.append(gain[last*STEP:start*STEP])
        if length:
            index = torch.linspace(start, stop-1, length, device=x.device).round().long()
            frames.append(x.index_select(1, index))
            if gain is not None:
                gap = gain[start*STEP:stop*STEP]
                envelopes.append(interpolate(gap[None, None], size=length*STEP,
                                             mode="linear", align_corners=True).flatten())
        last = stop
    frames.append(x[:, last:])
    if gain is not None:
        envelopes.append(gain[last*STEP:])
    return torch.cat(frames, dim=1), torch.cat(envelopes) if gain is not None else None


class WaveformPauses:
    """Carry only a sentence's unresolved trailing silence into the next window."""

    def __init__(self, config, trace):
        self.config = config
        self.trace = trace
        self.schedule = None
        self.inside = False
        self.previous = None
        self.tail = b""
        self.tail_trace = None

    def edits(self, text, counts, internal, carried):
        edits = []
        if self.previous is not None:
            before, before_inside, emitted = self.previous
            row = reading_turns.boundary(before, text, before_inside,
                                         continuous=self.config.get("continuous", False))
            if reading_turns.enabled(row, self.config):
                total = emitted+carried+counts[0]
                seconds, = reading_turns.predict([row], self.config)
                target = max(0, reading_turns.duration_frames(total, seconds, self.config)-emitted)
                if target != carried+counts[0]:
                    edits.append((0, int(carried+counts[0]), target))
        target = counts.copy()
        reading_turns.adjust(text, self.inside, internal, target, self.config)
        ends = carried+np.r_[0, np.cumsum(counts)]
        for i in np.flatnonzero(target != counts):
            edits.append((int(ends[i]), int(ends[i+1]), int(target[i])))
        return edits

    def record(self, x, gain, edits, end):
        if self.tail_trace is not None:
            before, before_gain = self.tail_trace
            if gain is not None or before_gain is not None:
                active = gain if gain is not None else before_gain
                if gain is None:
                    gain = active.new_ones(x.shape[1]*STEP)
                if before_gain is None:
                    before_gain = active.new_ones(before.shape[1]*STEP)
                gain = torch.cat((before_gain, gain))
            x = torch.cat((before, x), dim=1)
        self.tail_trace = (x[:, end:].clone(), gain[end*STEP:].clone() if gain is not None else None)
        self.trace(*annotations(x[:, :end], gain[:end*STEP] if gain is not None else None, edits))

    def play(self, text, clock, x, gain, pcm):
        counts, internal = clock
        carried = len(self.tail)//PCM_FRAME
        edits = self.edits(text, counts, internal, carried)
        if self.schedule is not None:
            self.schedule(carried, edits)
        trailing = int(counts[-1])
        _, open_end = quoted(text, self.inside)
        eligible = not self.config.get("continuous") or (open_end and text.rstrip().endswith("."))
        held = max(0, trailing-DECAY) if eligible and TERMINAL.search(text) else 0
        end = carried+x.shape[1]-held
        cursor = PcmCursor(chain((self.tail,), pcm) if carried else pcm)
        if self.trace is not None:
            self.record(x, gain, edits, end)
        position = 0
        for start, stop, length in edits:
            yield from cursor.take(start-position)
            gap = b"".join(cursor.take(stop-start))
            if length:
                yield resize_pause(np.frombuffer(gap, "<i2"), length*STEP,
                                   quiet=self.config.get("quiet", False)).tobytes()
            position = stop
        yield from cursor.take(end-position)
        self.tail = b"".join(cursor.take(held))
        self.previous = text, self.inside, trailing-held
        self.inside = open_end

    def finish(self):
        if self.tail:
            if self.trace is not None:
                self.trace(*self.tail_trace)
            yield self.tail

