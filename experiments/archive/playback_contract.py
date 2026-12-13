# SPDX-License-Identifier: GPL-3.0-only
"""Versioned projection of tuned inventory manifests onto single-part playback."""

from experiments.archive.bank import CATALOG_COUNT, KEY_COUNT, RATE, sample_address
from experiments.archive.intonation import header_pitch
from experiments.archive.sample_onsets import BEND_RANGES
from experiments.archive.vowel_loop import loop_fields

VERSION = 1
ADDRESSES = frozenset(sample_address(i) for i in range(CATALOG_COUNT*KEY_COUNT))


def playback_patch(bank):
    """Keep only tuning, routing and sample data needed after MIDI serialization."""
    if (bank.get("playback_version", VERSION) != VERSION or bank.get("rate", RATE) != RATE
            or bank.get("bend_range") not in BEND_RANGES or bank.get("intonation_zones")):
        raise ValueError("Unsupported tuned bank format")
    result = dict(playback_version=VERSION, rate=RATE, bend_range=bank["bend_range"],
                  osc_detune=bank.get("osc_detune", 64), units=[])
    if bank.get("parallel_bp12"):
        cutoff, resonance = bank["parallel_bp12"]
        if any(type(v) is not int or not 0 <= v <= 127 for v in (cutoff, resonance)):
            raise ValueError("Invalid filter settings")
        result["parallel_bp12"] = [cutoff, resonance]
    seen, paths = set(), set()
    for unit in bank["units"]:
        address = unit["selector"], unit["key"], unit["velocity"]
        if address not in ADDRESSES or address in seen or unit["file"] in paths:
            raise ValueError("Invalid or duplicate sample address")
        seen.add(address)
        paths.add(unit["file"])
        rate = unit.get("storage_rate", RATE)
        header_pitch(unit["key"], rate, result["osc_detune"])
        if unit["frames"] <= 0 or unit["frames"]*rate % RATE:
            raise ValueError("Invalid sample length")
        if "loop" in unit:
            if rate != RATE:
                raise ValueError("Expected full-rate loop")
            loop_fields(*unit["loop"], unit["frames"])
        fields = ("file", "key", "velocity", "selector", "frames", "loop", "storage_rate")
        result["units"].append({k: unit[k] for k in fields if k in unit})
    if not seen:
        raise ValueError("Empty playback bank")
    return result
