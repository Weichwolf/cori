#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Backpropagate matched inventory word spectra to a shared bank of frozen MIDI regions."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE, write_sample
from experiments.archive.book_cases import audit_bank
from experiments.archive.breath import NEUTRAL
from experiments.archive.build_bank import valid_cut
from experiments.evaluation.compare_book import words
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.intonation import PHASE_ONE, TAPS, phase_table, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import anchors_for
from experiments.archive.speech import pcm_file, PRELUDE, read_voice

CROSSOVERS = (245, 420, 700, 1100, 1650, 2400, 3400, 4900, 7000, 9500)
BANDS = len(CROSSOVERS)+1


def basis(x, unit, ids):
    """Complementary zero-phase bands with a short protected endpoint margin."""
    rate = unit.get("storage_rate", RATE)
    t = np.arange(len(x))
    first, last = np.flatnonzero(x)[[0, -1]]
    margin = np.minimum(t-first, last-t)
    fade = np.sin(.5*np.pi*np.clip((margin-8)/(.001*rate), 0, 1))**2
    if "loop" in unit or unit.get("inhale"):
        fade[:] = 0
    low = [np.zeros(len(x))]
    for f in CROSSOVERS:
        low.append(sosfiltfilt(butter(2, f, fs=rate, output="sos"), x))
    low.append(x)
    bands = np.diff(np.stack(low), axis=0).T * fade[:, None]
    labels = np.array([ids[p] for p in unit["phones"]])
    a = np.array(anchors_for(unit))*rate/RATE
    index = np.interp(t, a, np.arange(len(a)))
    left = np.floor(index).astype(int)
    right = np.minimum(len(labels)-1, left+1)
    return bands.astype(np.float32), labels[left], labels[right], (index-left).astype(np.float32)


def inventory(folder):
    rows = json.loads((folder/"inventory.json").read_bytes())
    if not rows or any(c["role"] != "inventory" or c["track"] in EXCLUDED
                       or not 0 < c["track"] < 100 or not c["id"].startswith(f'{c["track"]:02}-')
                       for c in rows):
        raise ValueError("Expected inventory-only calibration readings")
    return rows


def address_plan(score, offsets):
    """Freeze Q15 controller trajectories and map one-shot contributions into the mix."""
    if score.get("balance"):
        raise ValueError("Fit the direct branch before adding parallel filters")
    phases, plan = {}, []
    for note in score["events"]:
        if "loop" in note:
            continue
        rate = note.get("storage_rate", RATE)
        if rate not in phases:
            phases[rate] = wheel_phase(score, rate)
        at = note["at"]
        start, length = offsets[note["file"]]
        pos = phases[rate][at:at+note["frames"]]-phases[rate][at]
        n = np.searchsorted(pos, length*PHASE_ONE)
        indices = np.arange(at, at+n)
        plan.append(np.stack([indices, start+pos[:n]//PHASE_ONE, (pos[:n] >> 7) & 255]))
    return np.concatenate(plan, axis=1).astype(np.int32)


def gain(score):
    control = np.full(score["frames"], float(NEUTRAL))
    steps = score.get("breath", [])
    for (a, value), (b, _) in zip(steps, [*steps[1:], (len(control), 0)]):
        control[a:b] = value
    width = round(.005*RATE) | 1
    return uniform_filter1d(control, width, origin=width//2, mode="constant", cval=NEUTRAL)/NEUTRAL


def paired_windows(grids, case):
    ref, syn = [words(grids/f"{case}--{suffix}.TextGrid") for suffix in ("original", "inventory")]
    match = SequenceMatcher(None, [r[2] for r in ref], [s[2] for s in syn], autojunk=False)
    clocks = []
    for i, j, count in match.get_matching_blocks():
        for k in range(count):
            clocks.append([[round((a+u*(b-a))*RATE) for u in np.linspace(.05, .95, 12)]
                           for a, b, _ in (ref[i+k], syn[j+k])])
    if not clocks:
        raise ValueError(f"No matched words in {case}")
    return np.stack(clocks).transpose(1, 0, 2).reshape(2, -1)


def criterion(x, centres, windows):
    import torch
    bands = []
    for win, filters, delta in windows:
        signal = x[(centres[:, None]+delta).clamp(0, len(x)-1)]
        spectrum = torch.fft.rfft(signal*win, n=2048)
        db = 10*torch.log10((spectrum.abs().square() @ filters).clamp_min(1e-9))
        bands.append(db-db.mean(1, keepdim=True))
    level = 10*torch.log10(signal.square().mean(1).clamp_min(1e-9))
    return (*bands, level-level.mean())


def grids():
    import torch
    freq = torch.linspace(0, RATE/2, 1025, device="cuda")
    mel = torch.log1p(freq/700)
    edges = torch.linspace(np.log1p(170/700), np.log1p(7300/700), 28, device="cuda")
    weights = (1-((mel[:, None]-edges[None, 1:-1])/(edges[1]-edges[0])).abs()).clamp_min(0)
    return [(torch.hann_window(n, device="cuda")*2/n, weights, torch.arange(n, device="cuda")-n//2)
            for n in (440, 1102, 1764)]


def prepare(folder, row, bank, offsets, windows):
    import torch
    case = row["id"]
    score = performance(folder/"midi"/f"{case}--inventory.mid", bank, PRELUDE)
    ref, syn = paired_windows(folder/"clean/grids", case)
    _, audio = wavfile.read(folder/"clips"/f"{case}--original.wav")
    target = criterion(torch.tensor(audio, device="cuda").float()/32768,
                       torch.tensor(ref, device="cuda"), windows)
    from experiments.archive.intonation import mix_bent
    dry = mix_bent(score, lambda name: bank["pcm"][name])
    return (address_plan(score, offsets), dry, gain(score).astype(np.float32),
            torch.tensor(syn, device="cuda"), target)


def train(source, folder, output, epochs):
    import torch
    bank = read_voice(source)
    audit_bank(source, bank, EXCLUDED)
    rows = inventory(folder)
    labels = sorted({p for u in bank["units"] for p in u["phones"]})
    ids = {label: i for i, label in enumerate(labels)}
    offsets, data = {}, []
    bank["pcm"] = {}
    cursor = 0
    for u in bank["units"]:
        name = u["file"]
        x = np.asarray(pcm_file(source, name, raw=True))
        bank["pcm"][name] = x
        offsets[name] = cursor, len(x)
        data.append(tuple(np.pad(v, [(3, 4)]+[(0, 0)]*(v.ndim-1)) for v in basis(x, u, ids)))
        cursor += len(x)+TAPS-1
    bands, left, right, w = [torch.tensor(np.concatenate(values), device="cuda")
                             for values in zip(*data, strict=True)]
    del data
    windows = grids()
    print("Preparing frozen MIDI", len(rows), flush=True)
    examples = [prepare(folder, row, bank, offsets, windows) for row in rows]
    table = torch.tensor(phase_table(), device="cuda", dtype=torch.float32)/(1 << 21)
    params = torch.zeros(len(ids), BANDS, device="cuda", requires_grad=True)
    shared = torch.zeros(BANDS, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([params, shared], lr=.028)
    rng = np.random.default_rng(415)
    test = [i for i, r in enumerate(rows) if r["track"]%5 == 0]
    fit = [i for i in range(len(rows)) if i not in test]
    if not test or not fit:
        raise ValueError("Expected separate calibration chapters")

    def evaluate(i):
        plan, dry, curve, centres, target = examples[i]
        out, base, phase = torch.as_tensor(plan, device="cuda").long()
        # Restrict differentiable work to source positions used by this passage.
        taps = base[:, None]+torch.arange(8, device="cuda")
        gain_db = 5*torch.tanh(params+shared)
        gains = torch.exp2(gain_db/6.0206)-1
        # Slowly varying phone weights are evaluated at the centre tap.
        centre = base+3
        effect = torch.lerp(gains[left[centre]], gains[right[centre]], w[centre, None])
        with torch.no_grad():
            filtered = torch.bmm(table[phase, None, :], bands[taps]).squeeze(1)
        delta = (filtered*effect).sum(-1)
        mix = torch.zeros(len(dry), device="cuda").index_add(0, out, delta)
        audio = (torch.as_tensor(dry, device="cuda")+mix*torch.as_tensor(curve, device="cuda"))/32768
        pred = criterion(audio, centres, windows)
        error = torch.stack([(a-b).abs().mean() for a, b in zip(pred, target, strict=True)])
        return error @ error.new_tensor([.22, .50, .28, .20])

    best = np.inf
    for epoch in range(epochs+1):
        if epoch:
            for i in rng.permutation(fit):
                optimizer.zero_grad(set_to_none=True)
                value = evaluate(i)+.22*params.square().mean()+.15*params.diff().square().mean()
                value.backward()
                optimizer.step()
        with torch.no_grad():
            loss = float(torch.stack([evaluate(i) for i in test]).mean())
            print(epoch, loss, round(torch.cuda.max_memory_allocated()/2**20), flush=True)
            if loss < best:
                best = loss
                values = (5*torch.tanh(params+shared)).cpu().numpy()
                result = dict(epoch=epoch, loss=loss, tracks=sorted({r["track"] for r in rows}),
                              gains=dict(zip(labels, values.tolist(), strict=True)))
                output.write_text(json.dumps(result, indent=2, allow_nan=False))


def export(source, profile, output, depth):
    model = json.loads(profile.read_bytes())
    if not model["tracks"] or set(model["tracks"]) & EXCLUDED:
        raise ValueError("Unexpected fit tracks")
    ids = {label: i for i, label in enumerate(model["gains"])}
    gains = 10**(depth*np.array(list(model["gains"].values()))/20)-1
    bank = read_voice(source)
    audit_bank(source, bank, EXCLUDED)
    output.mkdir()
    (output/"units").mkdir()
    for name in ('bank.json', "phrase-model.json", "stress.dict", "pronunciation.dict", "prosody.json"):
        shutil.copyfile(source/name, output/name)
    skipped = 0
    for unit in bank["units"]:
        name = unit["file"]
        x = np.asarray(pcm_file(source, name, raw=True))
        bands, left, right, w = basis(x, unit, ids)
        delta = np.sum(bands*((1-w[:, None])*gains[left]+w[:, None]*gains[right]), axis=1)
        y = x.astype(float)+delta
        if y.max() > 32767 or y.min() < -32768:
            y = y*min(32767/max(1., y.max()), 32768/max(1., -y.min()))
        pcm = np.rint(y).astype("<i2")
        if not valid_cut(pcm):
            # Keep quiet source tails intact if the correction suppresses their peak.
            pcm = x
            skipped += 1
        write_sample(output/name, pcm.tobytes(), unit["key"], unit.get("storage_rate", RATE))
    print("Unchanged low-level regions", skipped)
    print(audit_bank(output, read_voice(output), EXCLUDED))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("profile", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", type=Path)
    mode.add_argument("--export", type=Path)
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--depth", type=float, default=1.)
    args = cli.parse_args()
    if args.fit:
        train(args.source, args.fit, args.profile, args.epochs)
    else:
        export(args.source, args.profile, args.export, args.depth)
