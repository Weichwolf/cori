#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit one-part bank storage and every address via CPU playback of Standard MIDI."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.archive.bank import CATALOG_COUNT, KEY_COUNT, RATE, sample_address
from experiments.archive.book_cases import audit_bank, early_releases
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.intonation import PHASE_ONE, TAPS, increment, playback_zones
from experiments.archive.midi_speech import DIN_FRAMES, performance, play_notes, note_messages
from experiments.archive.speech import PRELUDE, direct_render, read_voice, to_midi


def header(data, unit):
    """Check the exported mono PCM and MIDI root key before projecting device pages."""
    rate = unit.get("storage_rate", RATE)
    pcm_bytes = unit["frames"] * rate * 2 // RATE
    fmt = struct.pack("<HHIIHH", 1, 1, rate, 2 * rate, 2, 16)
    smpl = struct.pack("<9I", 0, 0, round(1e9 / rate), unit["key"], 0, 0, 0, 0, 0)
    expected = (b"RIFF" + struct.pack("<I", 80 + pcm_bytes) + b"WAVEfmt " +
                struct.pack("<I", len(fmt)) + fmt + b"smpl" + struct.pack("<I", len(smpl)) +
                smpl + b"data" + struct.pack("<I", pcm_bytes))
    if not data.startswith(expected) or len(data) != len(expected) + pcm_bytes:
        raise ValueError(f"Unexpected WAV header or sample length: {unit['file']}")

    if "loop" in unit:
        pcm = np.frombuffer(data, "<i2", offset=len(expected))
        a, b = unit["loop"]
        if (not TAPS <= a < b < len(pcm) or not pcm[a-1] <= 0 < pcm[a]
                or not pcm[b-1] <= 0 < pcm[b]
                or not np.array_equal(pcm[a-TAPS:a], pcm[b-TAPS:b])):
            raise ValueError(f"Discontinuous loop return: {unit['file']}")


def check_addresses(bank):
    possible = {sample_address(i) for i in range(CATALOG_COUNT * KEY_COUNT)}
    paths = set()
    for unit in bank["units"]:
        if unit["file"] in paths:
            raise ValueError(f"Duplicate region path: {unit['file']}")
        paths.add(unit["file"])
    used = set()
    for zone in playback_zones(bank):
        address = zone["selector"], zone["key"], zone["velocity"]
        if address not in possible or address in used:
            raise ValueError(f"Invalid or duplicate one-part address: {address}")
        used.add(address)
    if not used or len({v[0] for v in used}) != bank["catalogues"]:
        raise ValueError("Incorrect catalogue count")


def exercise(directory, bank, scratch):
    units = {u["file"]: u for u in bank["units"]}
    zones = list(playback_zones(bank))
    digest = sha256()
    for start in range(0, len(zones), 64):
        batch = zones[start:start + 64]
        cursor = 0
        events = []
        for unit in batch:
            gate = unit["frames"]
            if "loop" in unit:
                gate += RATE // 10
            elif bank.get("bend_range"):
                rate = unit.get("storage_rate", RATE)
                frames = unit["frames"] * rate // RATE
                gate = (frames * PHASE_ONE + increment(0, rate) - 1) // increment(0, rate)
            events.append(dict(key=unit["key"], velocity=unit["velocity"], at=cursor, frames=gate, gate=gate))
            cursor += gate + max(DIN_FRAMES, RATE // 10)
        score = dict(events=events, frames=cursor)
        mid = scratch / "addresses.mid"
        to_midi(score, mid)
        decoded = performance(mid, bank, PRELUDE)
        if decoded != play_notes(note_messages(score), bank):
            raise ValueError(f"Changed MIDI events in batch {start}")
        if [e["file"] for e in decoded["events"]] != [u["file"] for u in batch]:
            raise ValueError(f"Incorrect sample mapping in batch {start}")
        if failed := early_releases(decoded, units):
            raise ValueError(f"Early release in batch {start}: {failed[0]}")
        wav = scratch / "addresses.wav"
        direct_render(directory, decoded, wav, -1)
        raw = wav.read_bytes()
        direct_render(directory, performance(mid, bank, PRELUDE), wav, -1)
        if raw != wav.read_bytes():
            raise ValueError(f"Unstable replay in batch {start}")
        rate, pcm = wavfile.read(wav)
        for note in decoded["events"]:
            data = pcm[note["at"]:note["at"] + note["frames"]]
            if rate != RATE or len(data) != note["frames"] or not np.any(data):
                raise ValueError(f"Silent or incomplete note: {note['file']}")
        digest.update(raw)
    return digest.hexdigest()


def report(directory):
    bank = json.loads((directory / 'bank.json').read_bytes())
    check_addresses(bank)
    storage = audit_bank(directory, read_voice(directory), EXCLUDED)
    reference = ROOT / "experiments/archive/reference"
    hashes = json.loads((reference / "hashes.json").read_bytes())
    old = json.loads((reference / 'bank.json').read_bytes())
    previous = {u["file"]: u for u in old["units"]}
    known = {hashes[name] for name in previous}
    def source(u):
        return u["track"], u["source_start"], u["source_stop"], tuple(u["phones"])

    shared = {source(u) for u in previous.values()} & {source(u) for u in bank["units"]}
    matches = Counter(distinct_shared_intervals=len(shared))
    for unit in bank["units"]:
        name = unit["file"]
        data = (directory / name).read_bytes()
        header(data, unit)
        digest = sha256(data).hexdigest()
        matches["same_path"] += name in previous
        matches["same_file_hash_at_path"] += hashes.get(name) == digest
        matches["known_file_hash_any_path"] += digest in known
        matches["same_source_at_path"] += name in previous and all(
            previous[name][k] == unit[k] for k in ("track", "source_start", "source_stop", "phones"))
    (ROOT / "local").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "local") as scratch:
        replay = exercise(directory, bank, Path(scratch))
    return dict(storage=storage, midi_replay_sha256=replay, reference_matches=matches,
                reference_region_count=len(previous),
                page_byte_change=storage["sample_page_bytes"] - old["sample_page_bytes"],
                half_rate=sum(u.get("storage_rate") == RATE // 2 for u in bank["units"]),
                loops=sum("loop" in u for u in bank["units"]),
                breaths=sum("inhale" in u for u in bank["units"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    print(json.dumps(report(cli.parse_args().bank), indent=2))
