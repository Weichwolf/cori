# SPDX-License-Identifier: GPL-3.0-only
"""Batched tuned one-part oscillator for training on decoded MIDI performances."""

import numpy as np
import torch
import triton
import triton.language as tl

from experiments.archive.bank import RATE
from experiments.archive.intonation import increment, phase_table
from experiments.archive.vowel_loop import release
from experiments.archive.playback_contract import playback_patch

BLOCK = 256


@triton.jit
def _voices(pcm, table, notes, tiles, phase, envelope, output, size: tl.constexpr):
    tile = tl.program_id(0)
    note = tl.load(tiles + 2*tile)
    pos = tl.load(tiles + 2*tile + 1) + tl.arange(0, size)
    row = notes + note*8
    at = tl.load(row)
    valid = pos < tl.load(row+1)
    base = tl.load(row+2)
    length = tl.load(row+3)
    lo = tl.load(row+4)
    hi = tl.load(row+5)
    gate = tl.load(row+6)
    track = tl.load(row+7)
    start = track + at
    q = tl.load(phase+start+pos, valid, 0) - tl.load(phase+start)
    index = (q >> 15).to(tl.int32)
    frac = ((q >> 7) & 255).to(tl.int32)
    valid = valid & ((hi > 0) | (index < length))
    total = tl.zeros((size,), tl.int64)
    for tap in tl.static_range(8):
        src = index + tap - 3
        wrapped = lo + (src-lo) % tl.maximum(1, hi-lo)
        src = tl.where((hi > 0) & (src >= hi), wrapped, src)
        x = tl.load(pcm+base+src, valid & (src >= 0) & (src < length), 0)
        weight = tl.load(table+8*frac+tap)
        total += x.to(tl.int64)*weight.to(tl.int64)
    # Round the signed fixed point accumulator to nearest, ties to even.
    floor = total >> 21
    rest = total & 2097151
    up = (rest > 1048576) | ((rest == 1048576) & ((floor & 1) == 1))
    value = tl.maximum(-32768, tl.minimum(32767, floor + up.to(tl.int64)))
    scale = tl.load(envelope+pos-gate, valid & (pos >= gate), 1.)
    scaled = value.to(tl.float64)*scale
    # All release coefficients are dyadic. Preserve exact half-way cases.
    lower = tl.floor(scaled).to(tl.int32)
    rem = scaled - lower.to(tl.float64)
    rounded = lower + ((rem > .5) | ((rem == .5) & ((lower & 1) == 1))).to(tl.int32)
    tl.atomic_add(output+at+pos, rounded, valid, sem="relaxed")


def cuda(array):
    return torch.as_tensor(array, device="cuda")


class Oscillator:
    """Resident PCM and integer interpolation tables shared by candidate batches."""

    def __init__(self, bank, load):
        bank = playback_patch(bank)
        self.bend = bank["bend_range"]
        self.offsets = {}
        chunks = []
        offset = 0
        for u in bank["units"]:
            data = np.asarray(load(u["file"]), dtype=np.int16)
            if len(data)*RATE != u["frames"]*u.get("storage_rate", RATE):
                raise ValueError("Bank length mismatch")
            self.offsets[u["file"]] = offset, len(data)
            offset += len(data)
            chunks.append(data)
        self.pcm = cuda(np.concatenate(chunks))
        self.table = cuda(phase_table().astype(np.int32))
        self.envelope = cuda(release())
        self.steps = cuda(np.array([[increment(w*self.bend/8192, r) for w in range(-8192, 8192)]
                                    for r in (RATE, RATE//2)], dtype=np.int32))

    def prepare(self, scores):
        return Batch(self, scores)


class Batch:
    """Concatenate ragged performances. Each voice subtracts its own initial phase."""

    def __init__(self, oscillator, scores):
        self.osc = oscillator
        self.scores = scores
        self.frames = sum(s["frames"] for s in scores)
        if not 0 < self.frames < 1 << 30:
            raise ValueError("Batch exceeds signed phase addressing")
        self.slices = []
        self.filtering = False
        self.has_breath = False
        notes, tiles, values, lengths = [], [], [], []
        offset = 0
        for s in scores:
            if s["bend_range"] != oscillator.bend:
                raise ValueError("Incompatible patch")
            self.filtering |= bool(s.get("balance"))
            self.has_breath |= bool(s.get("breath"))
            self.slices.append(slice(offset, offset+s["frames"]))
            start, previous = 0, 0
            for end, wheel in [*s["wheel"], (s["frames"], 0)]:
                if not start <= end <= s["frames"] or not -8192 <= wheel <= 8191:
                    raise ValueError("Invalid wheel")
                values.append(previous+8192)
                lengths.append(end-start)
                start, previous = end, wheel
            for n in s["events"]:
                base, length = oscillator.offsets[n["file"]]
                track = self.frames if n.get("storage_rate", RATE) != RATE else 0
                count = n["frames"]
                if not 0 <= n["at"] < n["at"]+count <= s["frames"]:
                    raise ValueError("Invalid note interval")
                if "gate" in n and not 0 <= count-n["gate"] <= len(oscillator.envelope):
                    raise ValueError("Invalid release duration")
                tiles.extend((len(notes), i) for i in range(0, count, BLOCK))
                notes.append((offset+n["at"], count, base, length, *n.get("loop", (0, 0)),
                              n.get("gate", count), track))
            offset += s["frames"]
        if not notes:
            raise ValueError("No MIDI notes")
        self.notes = cuda(np.array(notes, np.int32))
        self.tiles = cuda(np.array(tiles, np.int32))
        self.wheel = cuda(np.array(values, np.int32))
        self.sections = cuda(np.repeat(np.arange(len(values), dtype=np.int32), lengths))
        if self.has_breath and not self.filtering:
            from experiments.archive.breath import NEUTRAL
            width = round(.005*RATE) | 1
            gain = np.ones(self.frames)
            for s, segment in zip(scores, self.slices, strict=True):
                control = np.full(s["frames"] + width, NEUTRAL)
                changes = s.get("breath", [])
                for (a, value), (b, _) in zip(changes, [*changes[1:], (s["frames"], 0)]):
                    control[width+a:width+b] = value
                acc = control.cumsum()
                gain[segment] = (acc[width:]-acc[:-width])/width/NEUTRAL
            self.gain = cuda(gain)

    def dry(self, wheel=None):
        osc = self.osc
        ids = (self.wheel if wheel is None else wheel)[self.sections]
        rates = osc.steps[:, ids]
        phase = torch.cumsum(rates, 1) - rates
        out = torch.zeros(self.frames, device="cuda", dtype=torch.int32)
        _voices[(len(self.tiles),)](osc.pcm, osc.table, self.notes, self.tiles, phase,
                                    osc.envelope, out, BLOCK)
        return out

    def render(self, wheel=None):
        mix = self.dry(wheel)
        if self.filtering:
            # Stateful swept IIR remains a CPU reference path.
            from experiments.archive.speech_filter import parallel
            from experiments.archive.breath import apply_control
            host = mix.cpu().numpy()
            for s, segment in zip(self.scores, self.slices, strict=True):
                if s.get("balance"):
                    host[segment] = parallel(host[segment], s["balance"], s["parallel_bp12"],
                                             s.get("filter_changes", ()))
                if s.get("breath"):
                    host[segment] = apply_control(host[segment], s["breath"])
            return cuda(host)
        if self.has_breath:
            return torch.round(mix*self.gain).int()
        return mix
