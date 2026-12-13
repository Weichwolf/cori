#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read the MIDI dialect used by the Cori sample player."""

import struct

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.intonation import playback_zones

RELEASE_GUARD = round(.006*RATE)


def note_messages(score):
    """Canonical performance in sample frames, without MIDI setup or preroll."""
    if "messages" in score:
        return [(t,bytes(payload)) for t,payload in score["messages"]]
    events = []
    next_key = {}
    for event in sorted(score["events"],key=lambda item: item["at"],reverse=True):
        key, start = event["key"], event["at"]
        limit = next_key.get(key,score["frames"]+1)-1
        stop = max(start+1,min(start+event.get("gate",event["frames"]+RELEASE_GUARD),limit))
        events.extend(((start,bytes((0x90|CHANNEL,key,event["velocity"]))),
                       (stop,bytes((0x80|CHANNEL,key,0)))))
        next_key[key] = start
    return sorted(events,key=lambda item:(item[0],item[1][0]))


def vlq(data, cursor):
    value = 0
    for _ in range(4):
        if cursor >= len(data):
            break
        byte = data[cursor]
        cursor += 1
        value = (value<<7)|(byte&127)
        if byte<128:
            return value,cursor
    raise ValueError("Malformed MIDI variable length field")


def read_tracks(path, *, allow_pitch_wheel=False):
    data = path.read_bytes()
    if data[:4] != b"MThd" or len(data)<14:
        raise ValueError("Expected a Standard MIDI File")
    size,kind,count,division = struct.unpack_from(">IHHH",data,4)
    if size<6 or kind not in (0,1) or not 0<division<32768:
        raise ValueError("Expected a PPQ-timed type 0 or 1 MIDI file")
    cursor = 8+size
    events = []
    tempos = []
    for _ in range(count):
        if data[cursor:cursor+4] != b"MTrk" or cursor+8>len(data):
            raise ValueError("Missing MIDI track")
        size = struct.unpack_from(">I",data,cursor+4)[0]
        track = data[cursor+8:cursor+8+size]
        if len(track)!=size:
            raise ValueError("Truncated MIDI track")
        cursor += 8+size
        offset = tick = running = 0
        while offset < len(track):
            delta,offset = vlq(track,offset)
            tick += delta
            if offset==len(track):
                raise ValueError("Missing MIDI event data")
            command = track[offset]
            if command>=128:
                offset += 1
                if command<240:
                    running = command
                else:
                    running = 0
            else:
                if not running:
                    raise ValueError("Invalid MIDI running status")
                command = running
            if command==255:
                if offset==len(track):
                    raise ValueError("Missing MIDI meta-event type")
                subtype = track[offset]
                length,offset = vlq(track,offset+1)
                if offset+length>len(track):
                    raise ValueError("Truncated MIDI meta-event")
                if subtype==81 and length==3:
                    tempos.append((tick,int.from_bytes(track[offset:offset+3],"big")))
                offset += length
            elif command in (240,247):
                # Part patch and Multi Edit Buffer are loaded separately in Python.
                length,offset = vlq(track,offset)
                if offset+length>len(track):
                    raise ValueError("Truncated MIDI SysEx packet")
                offset += length
            else:
                family = command&240
                length = 1 if family in (192,208) else 2
                payload = track[offset:offset+length]
                if len(payload)!=length or any(byte>127 for byte in payload):
                    raise ValueError("Malformed MIDI channel message")
                if command&15==CHANNEL:
                    if family not in (128,144) and not (allow_pitch_wheel and
                            (family==224 or (family==176 and payload[0] in (2,53,80,81)))):
                        raise ValueError(f"Unsupported speech MIDI event {command:#x}")
                    events.append((tick,command,*payload))
                offset += length
    if not events:
        raise ValueError("No speech notes were found on the speech part")
    if any(tick or tempo!=500000 for tick,tempo in tempos):
        raise ValueError("This speech renderer requires the compiler's fixed MIDI tempo")
    # Preserve wire order at equal ticks, including a wheel reset before a note.
    return division,sorted(events, key=lambda event:event[0])


def play_notes(events, bank):
    units={(item["key"],item["velocity"]):item for item in playback_zones(bank)}
    bend_range = bank.get("bend_range", 0)
    if bend_range:
        from experiments.archive.sample_onsets import BEND_RANGES, catalogue_key
        if bend_range not in BEND_RANGES or bank.get("intonation_zones"):
            raise ValueError("Bend playback requires a supported bend range without shared zones")
    wheel = 0
    changes = []
    breath = []
    balance = []
    filter_changes = []
    playing = {}
    score = []
    for frame,(command,key,velocity) in events:
        if command&240==224:
            if not bend_range:
                raise ValueError("Pitch wheel requires a tuned speech bank")
            wheel = key + (velocity << 7) - 8192
            changes.append((frame, wheel))
        elif command&240==176:
            if key in (53,80,81) and bank.get("parallel_bp12") and bend_range:
                if key==53:
                    balance.append((frame,velocity))
                else:
                    filter_changes.append((frame,key,velocity))
                continue
            if key!=2 or not bend_range:
                raise ValueError("Expected breath control or a configured parallel filter on a tuned speech bank")
            breath.append((frame,velocity))
        elif command&240==144 and velocity>0:
            if bend_range and catalogue_key(key,wheel,bank.get("osc_detune",64),bend_range) != key:
                raise ValueError(f"Pitch wheel selects another sample at frame {frame}")
            unit = units.get((key,velocity))
            if unit is None:
                raise ValueError(f"Unmapped MIDI note {key}, velocity {velocity}")
            if key in playing:
                raise ValueError(f"Overlapping speech triggers for MIDI key {key}")
            note={"at":frame,"file":unit["file"],"frames":unit["frames"]}
            if "storage_rate" in unit:
                from experiments.archive.intonation import header_pitch
                if not bend_range or "loop" in unit:
                    raise ValueError("Mixed rates require tuned one-shot samples")
                header_pitch(key,unit["storage_rate"],bank.get("osc_detune",64))
                note["storage_rate"]=unit["storage_rate"]
            if "loop" in unit:
                from experiments.archive.vowel_loop import loop_fields
                if not bend_range:
                    raise ValueError("Sustain requires a tuned bank")
                loop_fields(*unit["loop"],unit["frames"])
                note["loop"]=unit["loop"]
            if "sample_increment" in unit:
                note["sample_increment"]=unit["sample_increment"]
            playing[key]=note
            score.append(note)
        elif key in playing:
            note=playing.pop(key)
            duration = frame-note["at"]
            note["frames"] = duration if bend_range else min(note["frames"],duration)
            if "loop" in note:
                from experiments.archive.vowel_loop import release
                note["gate"] = duration
                note["frames"] += len(release())
    if not score:
        raise ValueError("No speech note onsets")
    if bend_range:
        if playing:
            raise ValueError("Tuned sample missing Note Off")
        last = max(note["at"]+note["frames"] for note in score)
        if changes:
            last = max(last, changes[-1][0])
        if breath:
            last = max(last,breath[-1][0])
        filtered = {}
        if balance:
            last = max(last,balance[-1][0])
            filtered = {"balance":balance,"parallel_bp12":bank["parallel_bp12"]}
        if filter_changes:
            last = max(last,filter_changes[-1][0])
            filtered["filter_changes"] = filter_changes
        return {**filtered,"rate":RATE, "events":score, "frames":last+round(.06*RATE),
                "wheel":changes, "bend_range":bend_range, "breath":breath}
    return {"rate":RATE,"events":score,
            "frames":max(note["at"]+note["frames"] for note in score)+round(.06*RATE)}


def performance(path, bank, preroll=0):
    division,events = read_tracks(path, allow_pitch_wheel=bool(bank.get("bend_range")))
    messages = ((max(0,round(tick*RATE/(2*division)-preroll*RATE)),(command,key,velocity))
                for tick,command,key,velocity in events)
    return play_notes(messages,bank)


# Three bytes at 31.25 kbit/s, including start and stop bits. Round up so
# successive controller messages cannot build a queue on a DIN connection.
DIN_FRAMES = (30*RATE+31249)//31250


def din_schedule(messages):
    """Reserve note attack times while keeping channel messages in wire order."""
    deadline = None
    planned = []
    for frame, data in reversed(messages):
        if data[0] & 240 == 144 and data[2]:
            deadline = frame
        elif deadline is not None:
            frame = min(frame, deadline)
        planned.append((frame, data))
        if deadline is not None:
            deadline = frame-DIN_FRAMES
    # At the start or in an infeasibly dense burst, send as soon as possible.
    free = 0
    result = []
    for frame, data in reversed(planned):
        at = max(frame, free)
        result.append((at, data))
        free = at+DIN_FRAMES
    return result


def schedule_balance(messages):
    """Insert independent CC53 edits only in unused serial transmission slots."""
    base, edits = [], []
    for frame, data in messages:
        is_balance = data[0] == (0xb0 | CHANNEL) and data[1] == 53
        (edits if is_balance else base).append((frame, data))
    fixed = din_schedule(base)
    # The mixer uses a smoothed absolute level. When the wire is busy,
    # coalesce obsolete levels and preserve the last reset to dry.
    index = 0
    free = 0
    result = []
    fixed.append((float("inf"), None))
    for frame, data in fixed:
        while index < len(edits):
            at = max(free, edits[index][0])
            if at + DIN_FRAMES > frame:
                break
            while index + 1 < len(edits) and edits[index + 1][0] <= at:
                index += 1
            result.append((at, edits[index][1]))
            free = at + DIN_FRAMES
            index += 1
        if data is not None:
            result.append((frame, data))
            free = frame + DIN_FRAMES
    return result
