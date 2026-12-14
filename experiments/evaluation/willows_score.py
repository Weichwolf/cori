#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate and align the reserved references after verifying frozen render hashes."""

import argparse
from difflib import SequenceMatcher
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.prepare_willows import EDITIONS, edition_sections, whisper_words
from experiments.evaluation.willows_panel import panel, paragraphs
from experiments.neural.turn_score import measure as gap_duration, spans
from experiments.neural.paragraph_playback import quiet
from experiments.neural.oracle_score import measure
from experiments.evaluation.listening_pairs import normalize
from experiments.evaluation.repeat_harmonics import harmonicity
from training.corpus.alignment_io import read_tier
from inference.frontend.clauses import clauses
from inference.models.reading_turns import seams
from training.corpus.fetch_corpus import valid
from training.corpus.prepare_corpus import ASR_RATE, WORD, clean, decode, export_wav
from training.corpus.realign_book import extend
from inference.models.vocoder import RATE


def verified_render(root, data):
    frozen = json.loads((root/"frozen.json").read_bytes())
    models = list(frozen["models"])
    expected = {"text.json"}
    expected.update(f"{m}/{key}{ext}" for m in models for key in data
                    for ext in (".wav", ".npy", ".gain.npy"))
    if not models or set(frozen["files"]) != expected:
        raise ValueError("Incomplete frozen render")
    for path, digest in frozen["files"].items():
        if sha256((root/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen data changed: {path}")
    if json.loads((root/"text.json").read_bytes()) != {key: list(row) for key, row in data.items()}:
        raise ValueError("Frozen text differs from the reserved panel")
    return models


def references(source, data, work, whisper, edition="willows"):
    work = work.resolve()
    book = edition_sections((source/"book.txt").read_text(encoding="utf-8-sig"), edition)
    project, archive, offset, development, _ = EDITIONS[edition]
    manifest = json.loads((source/'corpus.json').read_bytes())
    if (manifest["project"], manifest["reader"], manifest["archive"]) != (project, "92", archive):
        raise ValueError("Expected the verified Cori Samuel edition")
    tracks = {row["track"]+offset: row for row in manifest["tracks"]}
    required = {track for track, *_ in data.values()}
    # Some archive tracks split one printed chapter. The protocol keeps the
    # paragraph ID stable while the locator can use either reserved part.
    sources = {track: {n for n in development if book[n-offset-1] == book[track-offset-1]}
               for track in required}
    selected = []
    for n in sorted({n for group in sources.values() for n in group}):
        row = tracks.get(n)
        if (row is not None and row["role"] == "development" and Path(row["name"]).name == row["name"] and
                valid(source/"audio"/row["name"], row)):
            selected.append(n)
        elif n in required:
            raise ValueError(f"Unverified development recording for track {n}")
    clips = work/"clips/cori"
    clips.mkdir(parents=True, exist_ok=True)
    (work/"isolated-words").mkdir(exist_ok=True)
    tasks = [(dict(tracks[n], track=n), None, source, work, "ffmpeg") for n in selected]
    if any(not (work/"isolated-words"/f"{n}.json").is_file() for n in selected):
        whisper_words(whisper, tasks)
    anchors = {}
    failures = {}
    for track in selected:
        blocks = [WORD.findall(clean(s)) for s in paragraphs(book[track-offset-1])]
        offsets = np.cumsum([0]+list(map(len, blocks)))
        printed = [word for block in blocks for word in block]
        heard = json.loads((work/"isolated-words"/f"{track}.json").read_bytes())
        links = {i+k: j+k for i, j, n in SequenceMatcher(
            None, printed, [w["word"] for w in heard], autojunk=False).get_matching_blocks()
                 for k in range(n)}
        for key, (t, index, _, words) in data.items():
            if track not in sources[t] or (key in anchors and track != t):
                continue
            lo, hi = map(int, offsets[index:index+2])
            # If a name or other endpoint differs in recognition, anchor
            # on a nearby word outside the paragraph and align the extra
            # book text along with it. Score only the original paragraph.
            left_index = next((k for k in range(lo, max(-1, lo-6), -1) if k in links), None)
            right_index = next((k for k in range(hi-1, min(len(printed), hi+5)) if k in links), None)
            if left_index is None or right_index is None:
                failures[key] = "could not locate a text endpoint"
                continue
            left, right = links[left_index], links[right_index]
            matched = sum(k in links for k in range(left_index, right_index+1))
            if matched/max(right_index-left_index+1, right-left+1) < .87:
                failures[key] = "low text anchor coverage"
                continue
            begin, end = heard[left]["start"], heard[right]["end"]
            previous = heard[left-1]["end"] if left else 0.
            next_word = heard[right+1]["start"] if right+1 < len(heard) else end+.2
            a = round((begin-min(.15, max(0., begin-previous)/2))*RATE)
            b = round((end+min(.15, max(0., next_word-end)/2))*RATE)
            prefix, suffix = printed[left_index:lo], printed[hi:right_index+1]
            anchors[key] = track, a, b, prefix, words, suffix
    ranges = {}
    for key in data:
        if key not in anchors:
            print(key, failures.get(key, "no verified reference track"), flush=True)
    for track in sorted({match[0] for match in anchors.values()}):
        native = decode("ffmpeg", source/"audio"/tracks[track]["name"], RATE)
        for key, (found, a, b, prefix, words, suffix) in anchors.items():
            if found != track:
                continue
            if track != data[key][0]:
                print(key, "located in archive track", track, flush=True)
            if prefix or suffix:
                print(key, "bracketed with", len(prefix), len(suffix), "context words", flush=True)
            label = [*prefix, *words, *suffix]
            export_wav(clips/(key+".wav"), native[2*a:2*b], RATE)
            ranges[key] = dict(track=track, start=len(prefix), labels=label)
            (clips/(key+".lab")).write_text(" ".join(label)+"\n")
    (work/"reference-ranges.json").write_text(json.dumps(ranges, indent=2)+"\n")
    grids = work/"grids"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    def mfa(*argv):
        subprocess.run(["mfa", *argv], check=True, env=env)

    words = {word for lab in clips.glob("*.lab") for word in lab.read_text().split()}
    if not words:
        raise ValueError("No reference passages could be anchored")
    dictionary = "english_uk_mfa"
    if edition != "willows":
        dictionary = extend(WORK/"hard20/pronunciation.dict", words, work, mfa, {})
    mfa("align", clips.parent, dictionary, "english_mfa", grids, "--num_jobs", "2",
        "--single_speaker", "--temporary_directory", work/"mfa", "--clean")
    return clips, grids/"cori"


def accent_direction(text, pitch, shared):
    """Score the direction of clear nearby pitch changes inside each clause."""
    lengths = [len(words) for words, _ in clauses(text, complete=True)]
    if sum(lengths) != pitch.shape[1]:
        raise ValueError("Expected one pitch row per word in the clause text")
    support = shared.sum(-1)
    cents = 1200*np.log2(np.where(shared, pitch, 1.))
    level = cents.sum(-1)/support.clip(min=1)
    first = 0
    count = 0
    correct = np.zeros(len(pitch)-1, dtype=int)
    for length in lengths:
        last = first+length
        for distance in range(1, min(5, length)):
            comparisons = level[:, first+distance:last]-level[:, first:last-distance]
            keep = ((support[first+distance:last] >= 2) & (support[first:last-distance] >= 2)
                    & (abs(comparisons[0]) >= 100))
            count += keep.sum()
            correct += ((comparisons[1:, keep]*comparisons[:1, keep]) > 0).sum(1)
        first = last
    return dict(pairs=int(count), correct=correct.tolist())


def pitch_movement(pitch, shared):
    """Measure the change between the two halves of each commonly voiced word."""
    halves = np.array_split(np.arange(pitch.shape[-1]), 2)
    support = [shared[:, half].sum(-1) for half in halves]
    usable = (support[0] >= 2) & (support[1] >= 2)
    cents = 1200*np.log2(np.where(shared, pitch, 1.))
    early, late = [cents[:, usable][:, :, half].sum(-1)/count[usable]
                   for half, count in zip(halves, support, strict=True)]
    change = late-early
    strong = abs(change[0]) >= 50
    return dict(change=change.tolist(), error=abs(change[1:]-change[:1]).tolist(), directions=int(strong.sum()),
                correct=((change[1:, strong]*change[:1, strong]) > 0).sum(1).tolist())


def sentence_gaps(text, times, rendered, reference, rate):
    parts = list(clauses(text, complete=True))
    ends = np.cumsum([len(words) for words, _ in parts])
    if not len(ends) or ends[-1] != len(times):
        raise ValueError("Expected one reference word per word in the clause text")
    rows = []
    for i, cues, pair in seams(text):
        if cues[3]:
            continue
        at = int(ends[i])
        start, stop = times[at-1][1], times[at][0]
        gaps = [gap_duration(r, at) for r in rendered]
        target = dict(ms=max(0., (stop-start)*1000), quiet30=quiet(reference, rate, start, stop, 30))
        rows.append(dict(at=at, mark=pair[0][1], target=target, values=gaps))
    return rows


def score(root, data, models, clips, grids, output, *, accents=False, movement=False, harmonics=False,
          gaps=False, mel_breakdown=False):
    results = []
    ranges_path = clips.parent.parent/"reference-ranges.json"
    ranges = json.loads(ranges_path.read_bytes()) if ranges_path.exists() else {}
    for key, (_, _, text, expected) in data.items():
        grid = grids/(key+".TextGrid")
        if not grid.exists():
            continue
        times = [(a, b, w) for a, b, w in read_tier(grid, "words") if w]
        aligned = ranges.get(key, dict(start=0, labels=expected))
        if [w for a, b, w in times] != aligned["labels"]:
            print(key, "reference word alignment differs", flush=True)
            continue
        first = aligned["start"]
        times = times[first:first+len(expected)]
        source = clips/(key+".wav")
        # Match active levels before spectral analysis so quiet references
        # do not encounter the analysis floor more often than syntheses.
        signal = resample_poly(.1*normalize(source), 320, 441)
        hop = ASR_RATE//100
        clock = (np.arange(len(signal)//hop)+.5)/100
        words = np.searchsorted([b for a, b, w in times], clock).clip(max=len(times)-1)
        active = (clock >= np.array([a for a, b, w in times])[words]) & (clock < times[-1][1])
        try:
            reference = measure(signal, words, active, ASR_RATE, hop, len(times))
        except ValueError:
            print(key, "reference word too short on the evaluation clock", flush=True)
            continue
        values = [reference]
        if harmonics:
            hnr_values = [harmonicity((words, active, signal, ASR_RATE, hop/ASR_RATE), len(times))]
        rendered = [spans(root/model, key, 1) for model in models]
        for model, (w, active, _, rate, step) in zip(models, rendered, strict=True):
            audio = .1*normalize(root/model/(key+".wav"))
            values.append(measure(audio, w, active, rate, round(step*rate), len(times)))
            if harmonics:
                hnr_values.append(harmonicity((w, active, audio, rate, step), len(times)))
        mel, pitch, duration, level = map(np.stack, zip(*values))
        shared = np.isfinite(pitch).all(0)
        span = None
        if shared.sum() >= 4:
            cents = 1200*np.log2(pitch[:, shared])
            span = np.diff(np.percentile(cents, [10, 90], axis=1), axis=0)[0].tolist()
        mel_error = mel[1:]-mel[0]
        results.append(dict(key=key, mel=np.sqrt(np.mean(mel_error**2, axis=(2, 3))).tolist(),
                            pitch=abs(1200*np.log2(pitch[1:, shared]/pitch[0, shared])).tolist(),
                            duration=abs(duration[1:]-duration[0]).tolist(),
                            level=abs(level[1:]-level[0]).tolist(),
                            voiced=np.isfinite(pitch).sum(axis=(1, 2)).tolist(), pitch_span=span))
        if mel_breakdown:
            # The two mean squares sum to the squared word distance.
            shape = mel_error.mean(axis=-1, keepdims=True)
            results[-1]["mel_shape"] = np.sqrt(np.mean(shape**2, axis=(2, 3))).tolist()
            results[-1]["mel_trajectory"] = np.sqrt(np.mean((mel_error-shape)**2, axis=(2, 3))).tolist()
            results[-1]["mel_mean_residual"] = shape.mean(axis=1).squeeze(-1).tolist()
        if accents:
            results[-1]["accent_direction"] = accent_direction(text, pitch, shared)
        if movement:
            results[-1]["pitch_movement"] = pitch_movement(pitch, shared)
        if gaps:
            sr, original = wavfile.read(source)
            results[-1]["sentence_gaps"] = sentence_gaps(text, times, rendered, original, sr)
        if harmonics:
            hn = np.stack(hnr_values)
            strong = hn[0] >= 10
            shared_hn = strong & np.isfinite(hn).all(0)
            results[-1].update(strong_harmonics=int(strong.sum()), harmonicity=hn[:, shared_hn].tolist())
        # Keep the original first and randomize the model order at a common active RMS.
        order = np.random.default_rng(int(key.replace("-", ""))).permutation(models)
        start = max(0, round((times[0][0]-.08)*RATE))
        stop = round((times[-1][1]+.08)*RATE)
        audio = [normalize(source)[start:stop], *[normalize(root/name/(key+".wav")) for name in order]]
        pair = np.concatenate([item for x in audio for item in (x, np.zeros(RATE//2))])
        wavfile.write(output/(key+"-listen.wav"), RATE,
                      np.rint(30000*pair/abs(pair).max()).astype(np.int16))
        results[-1]["order"] = order.tolist()
    if not results:
        raise ValueError("No usable reserved references")
    (output/"scores.json").write_text(json.dumps(dict(models=models, results=results),
                                                indent=2, allow_nan=False)+"\n")
    print("Passages", len(results), "models", models)
    print("Voiced measurements incl reference", np.sum([r["voiced"] for r in results], axis=0))
    pitch_spans = [r["pitch_span"] for r in results if r["pitch_span"] is not None]
    if pitch_spans:
        print("Passage pitch span P90–P10 incl reference", np.median(pitch_spans, axis=0).round(3))
    for field in ("mel", "pitch", "duration", "level"):
        x = np.concatenate([r[field] for r in results], 1)
        print(field, x.shape[1], np.median(x, axis=1).round(3))
    if mel_breakdown:
        for field in ("mel_shape", "mel_trajectory"):
            x = np.concatenate([r[field] for r in results], 1)
            print(field, x.shape[1], np.median(x, axis=1).round(3))
        residual = np.average([r["mel_mean_residual"] for r in results],
                              weights=[len(r["mel"][0]) for r in results], axis=0)
        print("Word-weighted mean spectral residual RMS", np.sqrt(np.mean(residual**2, axis=1)).round(3))
    if accents:
        count = sum(r["accent_direction"]["pairs"] for r in results)
        correct = np.sum([r["accent_direction"]["correct"] for r in results], axis=0)
        print("Accent direction", count, (correct/max(count, 1)).round(4))
    if movement:
        rows = [r["pitch_movement"] for r in results]
        errors = np.concatenate([r["error"] for r in rows], axis=1)
        if errors.shape[1]:
            changes = np.concatenate([r["change"] for r in rows], axis=1)
            print("Median absolute within-word movement incl reference", np.median(abs(changes), axis=1).round(3))
            print("Within-word pitch movement MAE", errors.shape[1], errors.mean(1).round(3))
        count = sum(r["directions"] for r in rows)
        correct = np.sum([r["correct"] for r in rows], axis=0)
        print("Within-word pitch direction", count, (correct/max(count, 1)).round(4))
    if gaps:
        pauses = [gap for r in results for gap in r["sentence_gaps"]]
        if pauses:
            for field in ("ms", "quiet30"):
                error = [[abs(g[field]-p["target"][field]) for g in p["values"]] for p in pauses]
                print("Sentence gap MAE", field, len(pauses), np.mean(error, axis=0).round(2))
    if harmonics:
        h = np.concatenate([r["harmonicity"] for r in results], axis=1)
        print("Strong reference HNR samples", sum(r["strong_harmonics"] for r in results), "shared", h.shape[1])
        if h.shape[1]:
            print("Median HNR incl reference", np.median(h, axis=1).round(3))
            print("Median absolute HNR error", np.median(abs(h[1:]-h[:1]), axis=1).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--edition", choices=EDITIONS, default="willows")
    cli.add_argument("--protocol", type=Path, help="Use the same protocol as the frozen render")
    cli.add_argument("--accents", action="store_true",
                     help="Also compare within-clause pitch direction between words")
    cli.add_argument("--movement", action="store_true",
                     help="Also compare pitch movement within commonly voiced words")
    cli.add_argument("--harmonics", action="store_true",
                     help="Compare harmonicity at shared phase points in strongly voiced reference words")
    cli.add_argument("--gaps", action="store_true",
                     help="Compare sentence gap duration and report quiet time for each reader")
    cli.add_argument("--mel-breakdown", action="store_true",
                     help="Separate word-average spectral error from its variation within the word")
    reference = cli.add_mutually_exclusive_group(required=True)
    reference.add_argument("--whisper-model", type=Path)
    reference.add_argument("--aligned-reference", type=Path,
                           help="Reuse the aligned excerpts from a previous score of this panel")
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = panel(args.source/"book.txt", args.edition, args.protocol)
    models = verified_render(args.frozen, data)
    if args.aligned_reference:
        args.output.mkdir()
        clips = args.aligned_reference/"clips/cori"
        grids = args.aligned_reference/"grids/cori"
    else:
        clips, grids = references(args.source, data, args.output, args.whisper_model, args.edition)
    score(args.frozen, data, models, clips, grids, args.output, accents=args.accents, movement=args.movement,
          harmonics=args.harmonics, gaps=args.gaps, mel_breakdown=args.mel_breakdown)
