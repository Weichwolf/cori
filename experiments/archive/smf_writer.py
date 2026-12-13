# SPDX-License-Identifier: GPL-3.0-only
"""Write millisecond-timed MIDI files and frame their events."""
import struct

SEPTET_MASK = 127
VLQ_CONTINUATION = 128


def vlq(value):
    """SMF delta/length: most-significant septet first, continuation bit set."""
    if not 0 <= value < 1 << 28:
        raise ValueError("MIDI delta/length out of range")
    result = [value & SEPTET_MASK]
    while value >> 7:
        value >>= 7
        result.insert(0, (value & SEPTET_MASK) | VLQ_CONTINUATION)
    return bytes(result)


def track(events, end):
    payload = bytearray()
    previous = 0
    for tick, message in sorted(events, key=lambda event: event[0]):
        if not previous <= tick <= end:
            raise ValueError('MIDI event is outside the scenario timeline')
        payload.extend(vlq(tick - previous))
        payload.extend(message)
        previous = tick
    payload.extend(vlq(end - previous) + b'\xff\x2f\0')
    return b'MTrk' + struct.pack('>I', len(payload)) + payload


def sysex_event(time, command):
    return time, b'\xf0' + vlq(len(command) - 1) + command[1:]
