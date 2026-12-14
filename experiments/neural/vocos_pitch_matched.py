# SPDX-License-Identifier: GPL-3.0-only
"""Fit Cori acoustics to spectra matched to the reader's predicted pitch."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import parselmouth
from parselmouth.praat import call
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.inflection_ceiling import track
from experiments.neural.mel_scales_waveform import Waveform
from experiments.neural.retime_data import matches, panel, ranks, reference, split
from experiments.neural.spectral_clock import average, digest
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocoder_resolution import hnr
from experiments.neural.willows_trials import reference_mix
from inference.cli import WORK, frame_inputs, load_network, read_lexicon
from inference.models.vocoder import RATE, SIZE, STEP
from inference.models.vocos_decoder import move_centres

ARMS = ("recorded", "pitch-matched")
SEEDS = (961, 962)
MAX_SHIFT = 300
HNR_FLOOR = 10.


def pitch_mapping(features, labels, onsets, actual, phone_ids, silence, origin, n):
    """Pair source and text frames within exactly matching non-silent phones."""
    starts = np.flatnonzero(features[:, -1] < -1+2/(7*np.exp(features[:, -2])))
    ends = np.r_[starts, len(features)]
    cuts = np.searchsorted(phone_ids, np.arange(len(labels)+1))-origin
    cuts = cuts.clip(0, n)
    forward = np.full(len(features), -1, dtype=np.int64)
    inverse = np.full(n, -1, dtype=np.int64)
    for text, recorded in matches(features[starts], actual, onsets, labels, silence):
        a, b = ends[text:text+2]
        c, d = cuts[recorded:recorded+2]
        if b > a and d > c:
            forward[a:b] = c+ranks(b-a, d-c)
            inverse[c:d] = a+ranks(d-c, b-a)
    return forward, inverse


def pitch_shift(recording, hz, shift):
    """Resynthesize the same inventory wave at original and altered pitches."""
    source = parselmouth.Sound(recording, RATE)
    manipulation = call(source, "To Manipulation", .01, 85., 485.)
    unchanged = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    tier = call(manipulation, "Extract pitch tier")
    call(tier, "Remove points between", 0., source.duration)
    for i in np.flatnonzero(hz > 0.):
        call(tier, "Add point", float(i*STEP/RATE), float(hz[i]*2**(shift[i]/1200)))
    call([tier, manipulation], "Replace pitch tier")
    shifted = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    if unchanged.shape != recording.shape or shifted.shape != recording.shape:
        raise ValueError("Pitch resynthesis changed the recording sample count")
    return np.stack((unchanged, shifted)).astype(np.float32)


def centered_mel(wave, renderer):
    spectra = torch.stft(wave, SIZE, STEP, window=renderer.window, return_complex=True)
    return (spectra.abs().transpose(-1, -2)[..., :-1, :] @ renderer.bank).clamp_min(1e-5).log()


def pitch_targets(wave, recorded, parent_audio, paired, renderer):
    """Transfer only a bounded change in Mel caused by moving voiced pitch."""
    original = wave.cpu().numpy()
    centres = np.arange(len(recorded))*STEP/RATE
    ref_pitch = track(original, RATE, centres, 485.)
    parent_pcm = parent_audio.cpu().numpy()
    other_times = np.arange(len(parent_pcm)//STEP)*STEP/RATE
    parent_pitch = track(parent_pcm, RATE, other_times, 485.)
    paired_pitch = parent_pitch[paired.clip(min=0)]
    eligible = ((paired >= 0) & (ref_pitch >= 92.) & (paired_pitch >= 92.)
                & (ref_pitch < 415.) & (paired_pitch < 415.) & (hnr(original, centres) >= HNR_FLOOR))
    shift = np.where(eligible, 1200*np.log2(paired_pitch.clip(min=1)/ref_pitch.clip(min=1)), 0)
    requested = np.convolve(shift.clip(-MAX_SHIFT, MAX_SHIFT), [.25, .50, .25], mode="same")
    requested[~eligible] = 0.
    active = eligible & (abs(requested) >= 30.)
    if not active.any():
        return recorded, np.zeros((3, 0), dtype=np.float32)
    requested[~active] = 0.
    shifted = pitch_shift(original, ref_pitch, requested)
    new_pitch = track(shifted[1], RATE, centres, 485.)
    comparable = active & (new_pitch > 0.)
    outcome = 1200*np.log2(new_pitch[comparable]/ref_pitch[comparable])
    metrics = np.stack((requested[comparable], outcome,
                        1200*np.log2(paired_pitch[comparable]/ref_pitch[comparable])))
    mels = centered_mel(torch.from_numpy(shifted).cuda(), renderer)
    change = (mels[1]-mels[0]).clamp(-1.5, 1.5)
    # Keep the source analysis on unvoiced or unreliably resynthesized frames.
    reliable = active.copy()
    reliable[comparable] = abs(outcome-requested[comparable]) < 90.
    reliable &= comparable
    return recorded+change*torch.from_numpy(reliable).to(recorded.device)[:, None], metrics


@torch.inference_mode()
def prepare(parent, output):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    if state.get("vocoder") != "vocos":
        raise ValueError("Expected the Cori + Vocos reader")
    renderer = Waveform(state)
    reader = load_network(state).cuda().eval()
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    records = [r for r in panel() if 70 <= (r[2][-1][1]-r[2][0][0])*RATE/(100*STEP) <= 1000]
    groups = [[], []]
    diagnostics = [[], []]
    replay = []
    since = time.monotonic()
    for start in range(0, len(records), 40):
        entries = records[start:start+40]
        sources = load([(key, name, parts) for key, name, parts, _, _ in entries])
        for (key, name, parts, text, _), (loaded, wave, native) in zip(entries, sources, strict=True):
            if key != loaded:
                raise ValueError("Inventory wave and aligned text differ")
            cohort = split(name)
            features = frame_inputs(reader, text, lexicon, state)[0]
            labels, onsets, phone_seq, _, phone_ids, _ = reference(name, parts, state["vocab"])
            origin = round(parts[0][0]*RATE/(100*STEP))
            to_source, to_text = pitch_mapping(features.numpy(), labels, onsets, phone_seq, phone_ids,
                                               state["vocab"]["#"], origin, len(native))
            keep = torch.from_numpy(to_source >= 0).cuda()
            if not keep.any():
                continue
            inputs = features[None].cuda()
            valid = torch.ones(inputs.shape[:2], dtype=torch.bool, device="cuda")
            mel, _, pitch, voice, _ = reader(inputs, valid)
            decoded = renderer.decoder(move_centres(mel).transpose(1, 2))[0]
            matched, stats = pitch_targets(wave, native, decoded, to_text, renderer)
            diagnostics[cohort].append(stats)
            indices = torch.from_numpy(to_source.clip(min=0)).cuda()
            if cohort == 1:
                native_audio = renderer.decoder(move_centres(native[None]).transpose(1, 2))
                native_spectrum = centered_mel(native_audio, renderer)[0]
                predicted_spectrum = centered_mel(decoded[None], renderer)[0]
                for label, error in (
                    ("native Mel", native_spectrum[indices]-native[indices]),
                    ("text Mel", predicted_spectrum-native[indices]),
                ):
                    selected = error[keep]
                    replay.append((label, float((selected-selected.mean()).abs().mean())))
            groups[cohort].append((key, features.half().cpu(), mel[0].half().cpu(),
                                   native[indices].half().cpu(), matched[indices].half().cpu(),
                                   keep.cpu(), pitch[0].half().cpu(), voice[0].half().cpu()))
        print("prepared", start+len(entries), "of", len(records), flush=True)
    for cohort, (rows, stats) in enumerate(zip(groups, diagnostics, strict=True)):
        requested, observed, exact = np.concatenate(stats, axis=1)
        accepted = abs(observed-requested) < 90.
        print(cohort, len(rows), "passages;", int(accepted.sum()), "of", len(accepted),
              "shifted frames measured within 90 cents of the request",
              "unshifted / shifted median distance to parent",
              round(float(np.median(abs(exact[accepted]))), 2),
              round(float(np.median(abs(exact[accepted]-observed[accepted]))), 2), flush=True)
    means = {label: float(np.mean([value for kind, value in replay if kind == label]))
             for label in ("native Mel", "text Mel")}
    print("Internal decoded Mel distance from recorded speech,", means, flush=True)
    torch.save(dict(parent=digest(parent), groups=groups, seconds=time.monotonic()-since, replay=means), output)


def pack(rows):
    lengths = torch.tensor([len(row[1]) for row in rows], device="cuda")
    x, prior, raw, matched, keep, pitch, voice = [
        pad_sequence(values, batch_first=True).cuda() for values in zip(*(r[1:] for r in rows), strict=True)]
    valid = torch.arange(x.shape[1], device=x.device) < lengths[:, None]
    return x.float(), prior.float(), raw.float(), matched.float(), keep, pitch.float(), voice.float(), valid, lengths


def metrics(net, renderer, data, mix, wave_check):
    x, prior, raw, matched, keep, pitch, voice, valid, length = data
    mel = net(x, valid)[0]
    raw_target, matched_target = torch.lerp(prior, raw, mix), torch.lerp(prior, matched, mix)
    frame = [average((mel-target).abs().mean(-1), keep) for target in (raw_target, matched_target)]
    hold = average((mel-prior).square().mean(-1), keep)
    if wave_check:
        n = int(length[0])
        tone = pitch[:1, :n]
        decoded, harmonics = renderer.measure(mel[:1, :n], tone)
        with torch.no_grad():
            _, parent_harmonics = renderer.measure(prior[:1, :n], tone)
        active = keep[:1, :n].clone()
        active[:, :28] = active[:, -28:] = False
        voice_mask = active & (voice[:1, :n] > 1.)
        wave_cost = average((decoded-raw[:1, :n]).abs().mean(-1), active)
        drift = average((harmonics-parent_harmonics).abs().mean(-1), voice_mask)
    else:
        wave_cost = drift = mel.new_zeros(())
    return torch.stack((*frame, hold, wave_cost, drift))


def fit(state, groups, renderer, args, arm, seed):
    rows, inner = groups
    rng = np.random.default_rng(seed)
    net = load_network(state).cuda().eval().requires_grad_(False)
    for part in (net.condition, net.back, net.mel):
        part.requires_grad_(True)
    weights = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=.00005, fused=True)
    mix = reference_mix("upper", "cuda")
    start = time.monotonic()
    curve, best = {}, float("inf")
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps+1):
        if step:
            data = pack([rows[i] for i in rng.integers(len(rows), size=4)])
            raw, matched, hold, wave, drift = metrics(net, renderer, data, mix, step % 4 == 0)
            spectral = matched if arm == "pitch-matched" else raw
            error = spectral+.20*hold+.20*wave+.32*drift
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.)
            optimizer.step()
        if step not in {0, min(75, args.steps), min(250, args.steps), args.steps}:
            continue
        with torch.no_grad():
            score = torch.stack([metrics(net, renderer, data, mix, True) for data in inner]).mean(0)
        curve[step] = score.tolist()
        print(arm, seed, step, [round(v, 5) for v in curve[step]], flush=True)
        selection = float(score[0]+.20*score[3]+.32*score[4])
        if not np.isfinite(selection):
            raise ValueError("Nonfinite internal acoustic score")
        if step and selection < best:
            best, selected = selection, step
            current = net.state_dict()
            checkpoint = dict(state, net={key: current[key].cpu() for key in state["net"]})
            output = args.output/f"{arm}-{seed}.pt"
            temp = output.with_suffix(".tmp")
            torch.save(checkpoint, temp)
            temp.replace(output)
    return dict(step=selected, curve=curve, seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()//2**20, parameters=sum(p.numel() for p in weights))


def train(args):
    cached = torch.load(args.cache, weights_only=True, map_location="cpu", mmap=True)
    if cached["parent"] != digest(args.parent):
        raise ValueError("Expected the exact parent of the pitch-matched cache")
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    train, held = cached["groups"]
    inner = [pack([row]) for row in held[::4]]
    renderer = Waveform(state)
    args.output.mkdir(parents=True)
    result = dict(parent=cached["parent"], fitting=len(train), internal=len(inner), runs={})
    for arm in args.arms:
        for seed in args.seeds:
            result["runs"][f"{arm}-{seed}"] = fit(state, (train, inner), renderer, args, arm, seed)
            (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    stages = cli.add_subparsers(dest="action", required=True)
    stage = stages.add_parser("prepare")
    stage.add_argument("cache", type=Path)
    stage = stages.add_parser("fit")
    stage.add_argument("cache", type=Path)
    stage.add_argument("output", type=Path)
    stage.add_argument("--steps", type=int, default=500)
    stage.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    stage.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(args.parent, args.cache)
    else:
        if args.steps < 1 or len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
            cli.error("Use a positive update budget and distinct arms and seeds")
        torch.set_float32_matmul_precision("high")
        train(args)
