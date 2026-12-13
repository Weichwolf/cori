#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Render text-only Python comparisons using frozen audiobook references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import CATALOG_COUNT, PAGE_BYTES, PAGES_PER_CATALOGUE_ALIGNMENT, RATE, sample_bytes
from inference.frontend.text import WORD
from experiments.archive.intonation import playback_zones
from experiments.archive.midi_speech import note_messages, performance, play_notes, read_tracks
from experiments.archive.speech import PRELUDE, Voice, compile_voice, direct_render, pcm_file, prepare_lexicon, read_voice, to_midi


def select_development(rows, count):
    candidates = [row for row in rows if row["role"]=="holdout" and row["track"]==6
                  and 15<=len(WORD.findall(row["text"]))<=38 and row["anchor_coverage"]>=.9
                  and row["text"].endswith((".","!","?")) and row["offset_seconds"]>=25]
    if len(candidates)<count:
        raise ValueError("Insufficient development passages")
    positions = (round(i*(len(candidates)-1)/(count+1)) for i in range(1,count+1))
    return [candidates[index] for index in positions]


def select_blind(path, encoded):
    protocol=json.loads(path.read_text())
    digest = sha256(encoded).hexdigest()
    if digest != protocol["manifest_sha256"]:
        # Isolated recognition has its own reviewed inventory digest. Accept it
        # only alongside the original, unmodified frozen excerpt protocol.
        directory = Path(__file__).resolve().parents[2] / "experiments/protocols"
        lock = directory / "isolated-inventory.json"
        reports = json.loads(lock.read_bytes()) if lock.exists() else {}
        approved = reports.get(path.stem)
        if (not approved or digest != approved["manifest_sha256"]
                or sha256(path.read_bytes()).hexdigest() != approved["protocol_sha256"]):
            raise ValueError("The aligned corpus differs from the frozen evaluation manifest")
    excerpts=protocol["blind_excerpts"]
    if len({excerpt["id"] for excerpt in excerpts})<12 or len({excerpt["track"] for excerpt in excerpts})<2:
        raise ValueError("The blind set requires at least twelve unseen audiobook excerpts")
    sources={row["id"]:row for row in json.loads(encoded)}
    if set(protocol["excluded_bank_tracks"])!={row["track"] for row in sources.values()
                                               if row["role"]=="holdout"}:
        raise ValueError("The reserved chapters differ from the frozen evaluation manifest")
    for excerpt in excerpts:
        source=sources[excerpt["id"]]
        if source["role"]!="holdout" or source["track"]==protocol["development_track"]:
            raise ValueError(f"Unexpected chapter for {excerpt['id']}")
        if any(excerpt[field]!=source[field] for field in ("track","text","offset_seconds","duration")):
            raise ValueError(f"Frozen excerpt does not match its corpus entry: {excerpt['id']}")
    return excerpts


def audit_bank(directory, data, forbidden):
    if any(unit["track"] in forbidden for unit in data["units"]):
        raise ValueError("The bank includes speech from a reserved chapter")
    if data.get("prosody") and set(data["prosody"]["training_tracks"]) & forbidden:
        raise ValueError("The prosody model includes speech from a reserved chapter")
    if data.get("midi_prosody") and data["midi_prosody"].training_tracks & forbidden:
        raise ValueError("The MIDI model includes speech from a reserved chapter")
    if set(data.get("phrase_model",{}).get("breath",{}).get("tracks",[])) & forbidden:
        raise ValueError("The breath model includes speech from a reserved chapter")
    if set(data.get("phrase_model",{}).get("rhythm_tracks",[])) & forbidden:
        raise ValueError("The rhythm model includes speech from a reserved chapter")
    if set(data.get("phrase_model",{}).get("vowel_tracks",[])) & forbidden:
        raise ValueError("The vowel contours include speech from a reserved chapter")
    if set(data.get("phrase_model",{}).get("duration_tracks",[])) & forbidden:
        raise ValueError("Vowel timing includes speech from a reserved chapter")
    if set(data.get("phrase_model",{}).get("comma_tracks",[])) & forbidden:
        raise ValueError("Comma timing includes speech from a reserved chapter")
    model = data.get("phrase_model",{})
    if "bend_filter" in model and "bias" in model["bend_filter"]:
        tracks = model["bend_filter"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved bend filter tracks")
    if "bend_variants" in model:
        tracks = model["bend_variants"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved bend variant tracks")
    if "final_hold" in model:
        tracks = model["final_hold"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved final vowel tracks")
    if "wheel_residual" in model:
        tracks = model["wheel_residual"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved wheel residual tracks")
    if "reading_rate" in model:
        tracks = model["reading_rate"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved reading rate tracks")
    if "reading_register" in model:
        tracks = model["reading_register"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved reading register tracks")
    if "phrase_register" in model:
        tracks = model["phrase_register"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved phrase register tracks")
    if "vowel_register" in model:
        tracks = model["vowel_register"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved vowel register tracks")
    if "vowel_direction" in model:
        tracks = model["vowel_direction"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved vowel direction tracks")
    if "breath_choice" in model:
        tracks = model["breath_choice"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved breath choice tracks")
    if model.get("breath_group"):
        tracks = model["breath_group"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved breath group tracks")
    if "comma_context" in model:
        tracks = model["comma_context"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved comma context tracks")
    if "boundary_time" in model:
        tracks = model["boundary_time"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved boundary timing tracks")
    if model.get("reading_pause"):
        tracks = model["reading_pause"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved reading pause tracks")
    if model.get("cadence"):
        tracks = model["cadence"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved cadence tracks")
    if model.get("phrase_forms"):
        tracks = model["phrase_forms"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Missing or reserved phrase form tracks")
    if model.get("comma_duration") and not model.get("comma_tracks"):
        raise ValueError("Missing comma duration training chapters")
    if "stress_clock" in model:
        tracks = model.get("stress_clock_tracks", [])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Invalid stress duration training chapters")
    if "phrase_net" in model:
        tracks = model["phrase_net"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Invalid phrase network training chapters")
    if "accent" in model:
        tracks = model["accent"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Invalid lexical stress training chapters")
    if "phrase_break" in model:
        tracks = model["phrase_break"].get("tracks",[])
        if not tracks or set(tracks) & forbidden:
            raise ValueError("Invalid phrase break training chapters")
    if model.get("word_pace") and not model.get("pace_tracks"):
        raise ValueError("Missing word pace training chapters")
    if set(model.get("pace_tracks",[])) & forbidden:
        raise ValueError("Word pace includes speech from a reserved chapter")
    addresses=set()
    for zone in playback_zones(data):
        address=zone["key"],zone["velocity"]
        if not 0<=zone["key"]<128 or address in addresses:
            raise ValueError(f"Invalid or duplicate MIDI sample address {address}")
        addresses.add(address)
    allocated=0
    for unit in data["units"]:
        rate = unit.get("storage_rate",RATE)
        if data.get("bend_range"):
            from experiments.archive.intonation import header_pitch
            header_pitch(unit["key"],rate,data.get("osc_detune",64))
        if rate != RATE:
            if "loop" in unit or not data.get("bend_range"):
                raise ValueError("Expected a tuned one-shot region for mixed rates")
        samples=np.asarray(pcm_file(directory,unit["file"],raw=True,expected_rate=rate))
        nonzero=np.flatnonzero(samples)
        if (len(samples)*RATE!=unit["frames"]*rate or not len(nonzero)
                or samples[0]!=0 or samples[-1]!=0
                or samples[nonzero[0]]<=0 or samples[nonzero[-1]]<=0):
            raise ValueError(f"Bad PCM bounds or crossings in {unit['file']}")
        if "loop" in unit:
            from experiments.archive.vowel_loop import loop_fields
            loop_fields(*unit["loop"],len(samples))
        pages=sample_bytes(len(samples))
        if pages!=unit["storage_bytes"]:
            raise ValueError(f"Unexpected page count in {unit['file']}")
        allocated+=pages
    reserve=CATALOG_COUNT*PAGE_BYTES*PAGES_PER_CATALOGUE_ALIGNMENT
    if allocated+reserve!=data["worst_case_footprint_bytes"]:
        raise ValueError("Recomputed sample layout differs from the bank manifest")
    files=(directory/'bank.json',directory/"prosody.json",directory/"prosody-midi.npz",directory/"phrase-model.json")
    metadata=sum(path.stat().st_size for path in files if path.exists())
    total=allocated+reserve+metadata
    if total>=data["budget_bytes"]:
        raise ValueError(f"Playback budget exceeded: {total:,} bytes")
    return {"sample_page_bytes":allocated,"catalogue_reserve_bytes":reserve,
            "metadata_bytes":metadata,"max_playback_bytes":total,
            "budget_bytes":data["budget_bytes"],"sample_count":len(data["units"]),
            "midi_zone_count":len(addresses)}


def early_releases(replay, units):
    """Check one-shot coverage at Note Off for direct, fixed-rate and bent playback."""
    from experiments.archive.intonation import wheel_phase, PHASE_ONE
    phases = {}
    shortened = []
    for index,event in enumerate(replay["events"]):
        if "loop" in event:
            continue
        unit = units[event["file"]]
        rate = unit.get("storage_rate",RATE)
        if replay.get("bend_range"):
            if rate not in phases:
                phases[rate] = wheel_phase(replay, rate)
            at = event["at"]
            phase = phases[rate]
            reached = int(phase[at + event["frames"]] - phase[at])
            missing = (unit["frames"] * rate // RATE) * PHASE_ONE - reached
        else:
            # Direct playback slices the output of tuned_pcm in output frames.
            step = event.get("sample_increment", PHASE_ONE)
            expected = round(unit["frames"] * PHASE_ONE / step)
            missing = (expected - event["frames"]) * PHASE_ONE
        if missing>0:
            shortened.append(dict(index=index,file=event["file"],key=unit["key"],
                                  missing_ms=round(missing*1000/(rate*PHASE_ONE),4)))
    return shortened


def midi_pauses(path, plan):
    """Locate intervals with no held notes, independently of forced alignment."""
    division, events = read_tracks(path,allow_pitch_wheel=True)
    boundaries = {c["first_event"]:c for c in plan["clauses"]}
    held = set()
    note_index = 0
    quiet = None
    gaps = []
    for tick,command,key,value in events:
        if command & 240 in (176,224):
            continue
        if command & 240 == 144 and value:
            if quiet is not None:
                gap_ms = (tick-quiet)*500/division
                if gap_ms > 35:
                    clause = boundaries.get(note_index)
                    gaps.append({"from_seconds":round(quiet/(2*division)-PRELUDE,5),
                                 "until_seconds":round(tick/(2*division)-PRELUDE,5),
                                 "duration_ms":round(gap_ms,2),
                                 "before_word":clause["words"][0] if clause else None,
                                 "punctuation":clause["before"] if clause else None})
            quiet = None
            held.add(key)
            note_index += 1
        else:
            held.discard(key)
            if not held:
                quiet = tick
    if held or note_index != len(plan["events"]):
        raise ValueError(f"MIDI note sequence does not match the plan for {path}")
    return gaps


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("grids",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    selection=parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--development",type=int)
    selection.add_argument("--holdout",type=Path)
    parser.add_argument("--g2p")
    args=parser.parse_args()
    encoded=(args.corpus/"clips.json").read_bytes()
    rows=json.loads(encoded)
    cases=select_blind(args.holdout,encoded) if args.holdout else select_development(rows,args.development)
    lexicon=prepare_lexicon("\n".join(case["text"] for case in cases),
                            args.bank/"pronunciation.dict",args.g2p)
    data=read_voice(args.bank)
    forbidden={row["track"] for row in rows if row["role"]=="holdout"}
    storage=audit_bank(args.bank,data,forbidden)
    voice=Voice(data,lexicon)
    releases = {}
    indexed = {u["file"]:u for u in data["units"]}
    playback_bank=json.loads((args.bank/'bank.json').read_text())
    models={item.stem:item for item in args.grids.rglob("*.TextGrid")}
    audio=args.output/"clips"
    synth=args.output/"synth"/"cori"
    labels=args.output/"grids"
    for folder in (audio,synth,labels):
        folder.mkdir(parents=True,exist_ok=True)
    (args.output/"storage.json").write_text(json.dumps(storage,indent=2)+"\n")
    pauses = {}
    for case in cases:
        ident=case["id"]
        score=compile_voice(case["text"],voice,args.bank)
        midi=args.output/f"{ident}.mid"
        to_midi(score,midi)
        path=synth/f"{ident}--python.wav"
        replay=performance(midi,playback_bank,PRELUDE)
        if replay != play_notes(note_messages(score),playback_bank):
            raise ValueError(f"MIDI serialization changed playback for {ident}")
        if replay.get("bend_range"):
            releases[ident] = early_releases(replay,indexed)
        pauses[ident] = midi_pauses(midi,score)
        direct_render(args.bank,replay,path,-1)
        shutil.copyfile(path,audio/path.name)
        path.with_suffix(".lab").write_text(case["text"].replace("\n"," ")+"\n")
        (args.output/f"{ident}.plan.json").write_text(json.dumps(score,ensure_ascii=False)+"\n")
        print(ident,len(score["events"]),flush=True)
    if releases:
        (args.output/"early-releases.json").write_text(json.dumps(releases,indent=2)+"\n")
    (args.output/"midi-pauses.json").write_text(json.dumps(pauses,indent=2)+"\n")
    # Reference audio and timing enter the workflow after all MIDI files and
    # Python renders have been produced.
    for case in cases:
        ident=case["id"]
        rate,source=wavfile.read(args.corpus/"decoded"/f"{case['track']:02}.wav",mmap=True)
        if rate!=RATE:
            raise ValueError("Unexpected source sample rate")
        start=round(case["offset_seconds"]*RATE)
        end=start+round(case["duration"]*RATE)
        wavfile.write(audio/f"{ident}--original.wav",RATE,source[start:end])
        shutil.copyfile(models[ident],labels/f"{ident}--original.TextGrid")


if __name__=="__main__":
    main()
