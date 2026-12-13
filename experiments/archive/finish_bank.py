#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Add pitch-controlled vowel sustains and air to a direct inventory bank."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import CATALOG_COUNT, KEY_COUNT, RATE, sample_address, sample_bytes, write_sample
from inference.frontend.text import VOWELS, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import BANK_RESERVE, Candidate, cut, edge_spectrum, level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.inhalation import prepare
from experiments.archive.intonation import header_pitch
from experiments.archive.loop_blend import blend
from experiments.archive.mixed_rate import pack
from experiments.archive.speech import pcm_file, read_voice
from experiments.archive.vowel_loop import choose

# Inventory breaths from the historical manifest, in decoded source frames.
AIR = ((15, 3931515, 3941217), (26, 36938380, 36951610), (28, 44781345, 44798985))


def vowels(corpus, tracks):
    clips = json.loads((corpus / "clips.json").read_bytes())
    if any(c["role"] != "inventory" or c["track"] in EXCLUDED for c in clips):
        raise ValueError("Expected isolated inventory")
    by_id = {c["id"]: c for c in clips}
    regions = defaultdict(list)
    for grid in sorted((corpus / "textgrids").rglob("*.TextGrid")):
        clip = by_id[grid.stem]
        track = clip["track"]
        tracks.add(track)
        origin = round(clip["offset_seconds"] * RATE)
        for start, stop, raw in read_tier(grid, "phones"):
            label = phone(raw)
            if label and label[0] in VOWELS and stop - start >= .085:
                regions[label].append((track, origin + round((start + stop) * RATE / 2)))
    return regions


def sustain(audio, label, track, centre, half=882):
    """Reject unstable pitch and require two matching rising crossings."""
    first, last = centre - half, centre + half
    left, p = level_and_pitch(audio, first)
    right, q = level_and_pitch(audio, last)
    if not (150 <= p <= 305 and abs(p - q) < 16 and min(left, right) > -33):
        return None
    candidate = Candidate((label, label), track, first, last, first - 660, last + 660, 0)
    result = cut(audio, candidate)
    if result is None:
        return None
    pcm, start, stop = result
    unit = dict(phones=[label, label], nucleus=True, frames=len(pcm), start=start, stop=stop,
                track=track, source_start=first, source_stop=last, pitch_start=p, pitch_end=q,
                level_start=left, level_end=right, band_start=edge_spectrum(audio, first),
                band_end=edge_spectrum(audio, last), storage_bytes=sample_bytes(len(pcm)))
    loop = choose(pcm, unit)
    if not loop:
        return None
    unit["loop"] = loop
    return unit, blend(pcm, loop)


def allocate(regions, decoded, cache, count):
    """Cover each vowel first, then favour frequent vowels with diminishing returns."""
    pools = {}
    for label, rows in sorted(regions.items()):
        pool = []
        for i in np.linspace(0, len(rows)-1, min(len(rows), 160), dtype=int):
            track, centre = rows[i]
            take = sustain(load_pcm(decoded, track, cache), label, track, centre)
            if take:
                pool.append(take)
        if pool:
            pools[label] = pool
    used = defaultdict(int)
    for _ in range(count):
        if not pools:
            break
        label = max(pools, key=lambda s: (not used[s], len(regions[s]) ** .5 / (1 + used[s])))
        pitch = (210, 185, 235, 165, 260)[used[label] % 5]

        def cost(take):
            u = take[0]
            p, q = u["pitch_start"], u["pitch_end"]
            return (abs((p+q)/2 - pitch) + abs(p-q)
                    + 2*abs(u["level_start"] - u["level_end"]))

        pool = pools[label]
        yield pool.pop(min(range(len(pool)), key=lambda i: cost(pool[i])))
        used[label] += 1
        if not pool:
            del pools[label]


def distribute(units):
    """Minimize shared keys for distinct units that can join on the same phone."""
    # MIDI Note Off identifies only the key, even across velocity layers.
    from scipy.optimize import linear_sum_assignment

    groups = defaultdict(list)
    for u in units:
        groups[u["selector"]].append(u)
    for _ in range(12):
        changed = False
        for selector, group in groups.items():
            starts, ends = defaultdict(int), defaultdict(int)
            for u in units:
                if u["selector"] != selector:
                    starts[u["phones"][0], u["key"]] += 1
                    ends[u["phones"][-1], u["key"]] += 1
            keys = sorted(u["key"] for u in group)
            costs = [[(len(keys)+1)*(starts[u["phones"][-1], k] + ends[u["phones"][0], k])
                      + int(k != u["key"]) for k in keys] for u in group]
            rows, cols = linear_sum_assignment(costs)
            for row, col in zip(rows, cols, strict=True):
                changed |= group[row]["key"] != keys[col]
                group[row]["key"] = keys[col]
        if not changed:
            break
    return sum(a["phones"][-1] == b["phones"][0] for a in units for b in units
               if a is not b and a["key"] == b["key"])


def compression_options(entries):
    """Rank actual page savings by high-band energy lost per saved byte."""
    options = []
    for i, (u, pcm) in enumerate(entries):
        if "loop" in u or "inhale" in u:
            continue
        try:
            header_pitch(u["key"], RATE // 2, 96)
        except ValueError:
            continue
        reduced = pack(u, pcm)
        if not reduced:
            continue
        saved = u["storage_bytes"] - reduced[0]["storage_bytes"]
        if saved > 0:
            power = abs(np.fft.rfft(pcm)) ** 2
            loss = power[len(power)*9//20:].sum() / max(1, power.sum())
            options.append((loss / saved, i, reduced))
    return sorted(options)


def serialize(bank, entries):
    units = [u for u, _ in entries]
    pages = sum(u["storage_bytes"] for u in units)
    bank.update(units=units, pcm_bytes=sum(x.nbytes for _, x in entries),
                sample_page_bytes=pages, worst_case_footprint_bytes=pages + BANK_RESERVE,
                catalogues=len({u["selector"] for u in units}), bend_range=3, osc_detune=96)
    return (json.dumps(bank, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def build(corpus, base, phrase, output, reserve=0):
    if reserve < 0:
        raise ValueError("Negative model reserve")
    bank = json.loads((base / 'bank.json').read_bytes())
    if bank["intonation_zones"] or any(u["track"] in EXCLUDED for u in bank["units"]):
        raise ValueError("Expected direct inventory bank")
    entries = [(u, np.asarray(pcm_file(base, u["file"], expected_rate=RATE), dtype="<i2"))
               for u in bank["units"]]
    tracks = set()
    regions = vowels(corpus, tracks)
    cache = {}
    decoded = corpus / "decoded"
    for track, first, last in AIR:
        if track not in tracks:
            raise ValueError("Missing inventory breath source")
        entries.append(prepare(load_pcm(decoded, track, cache), track, first, last, len(entries)))
    for unit, pcm in allocate(regions, decoded, cache, CATALOG_COUNT * KEY_COUNT - len(entries)):
        selector, key, velocity = sample_address(len(entries))
        unit.update(selector=selector, key=key, velocity=velocity, file=f"units/{len(entries):04}.wav")
        entries.append((unit, pcm))
    conflicts = distribute([u for u, _ in entries])
    print(f"{conflicts} potential adjacent key conflicts")
    output.mkdir()
    (output / "units").mkdir()
    for name in ("prosody.json", "pronunciation.dict"):
        shutil.copyfile(base / name, output / name)
    model = json.loads(phrase.read_bytes())
    model.update(din_schedule=True, pitch_feedback=.7, bend_timing=.7, glide_ms=3)
    (output / "phrase-model.json").write_text(json.dumps(model, separators=(",", ":")))
    other = sum(p.stat().st_size for p in output.glob("*.json"))
    write_fitted(output, bank, entries, other, reserve)


def write_fitted(output, bank, entries, other, reserve=0):
    """Pack the lowest-cost eligible entries until all serialized metadata fits."""
    options = iter(compression_options(entries))
    while True:
        manifest = serialize(bank, entries)
        excess = bank["worst_case_footprint_bytes"] + len(manifest) + other + reserve - bank["budget_bytes"]
        if excess < 0:
            break
        while excess >= 0:
            option = next(options, None)
            if option is None:
                raise ValueError("Insufficient page savings")
            _, i, reduced = option
            excess -= entries[i][0]["storage_bytes"] - reduced[0]["storage_bytes"]
            entries[i] = reduced
    for unit, pcm in entries:
        write_sample(output / unit["file"], pcm.tobytes(), unit["key"], unit.get("storage_rate", RATE))
    (output / 'bank.json').write_bytes(manifest)
    print(audit_bank(output, read_voice(output), EXCLUDED))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "base", "phrase", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--reserve", type=int, default=0, help="Bytes for additional compiler weights")
    args = cli.parse_args()
    build(args.corpus, args.base, args.phrase, args.output, args.reserve)
