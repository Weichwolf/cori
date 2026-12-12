#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the text stream one utterance at a time and compare SMF replay."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter

from bank import RATE
from book_cases import early_releases
from midi_speech import performance, play_notes
from speech import PRELUDE, direct_render, read_voice, to_midi

TEXT = ("Good evening.",
        "I left my headphones on the train this morning.",
        "Could you send a message to my smartphone?")


LONG_FIRST = ("The ignorance of the early philosophers on these and several other points "
              "served to decrease their credit with me.")


async def capture(source,sentences=TEXT):
    start = perf_counter()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,str(Path(__file__).with_name("speech.py")),"--bank",str(source),"--stream",
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE)
    messages = []
    timings = []
    try:
        header = json.loads(await proc.stdout.readline())
        startup = perf_counter()-start
        if header["sample_rate"] != RATE:
            raise ValueError("Unexpected speech sample rate")
        end = 0
        ready = perf_counter()
        for sentence in sentences:
            start = perf_counter()
            proc.stdin.write((sentence+"\n").encode())
            await proc.stdin.drain()
            count = len(messages)
            while True:
                event = json.loads(await proc.stdout.readline())
                if "buffer_end" in event:
                    # Require the full block before its scheduled start. This includes
                    # serialization and pipe delivery as seen by the MIDI consumer.
                    received = perf_counter()
                    deadline = (end/RATE if end else PRELUDE)
                    margin = 1000*(deadline-(received-ready))
                    end = event["buffer_end"]
                    if len(messages)==count or messages[-1][0]>=end:
                        raise ValueError("Invalid MIDI buffer boundary")
                    timings.append(dict(text=sentence,compile_ms=event["compile_ms"],
                                        elapsed_ms=round(1000*(received-start),3),
                                        margin_ms=round(margin,3)))
                    break
                frame = event["frame"]
                if frame<end or (messages and frame<messages[-1][0]):
                    raise ValueError("MIDI events out of order")
                messages.append((frame,event["midi"]))
        proc.stdin.close()
        if await proc.stdout.read() or await proc.wait():
            raise ValueError("Unexpected stream termination")
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.communicate()
    return dict(messages=messages,frames=end),dict(startup_ms=round(startup*1000,3),blocks=timings)


def check(source,output,sentences=TEXT):
    output.mkdir()
    score,report = asyncio.run(asyncio.wait_for(capture(source,sentences),timeout=30))
    midi = output/"speech.mid"
    to_midi(score,midi)
    bank = read_voice(source)
    live = play_notes(score["messages"],bank)
    replay = performance(midi,bank,PRELUDE)
    if early_releases(replay,{u["file"]:u for u in bank["units"]}):
        raise ValueError("One-shot ended early")
    direct_render(source,live,output/"stream.wav",-1)
    direct_render(source,replay,output/"replay.wav",-1)
    if (output/"stream.wav").read_bytes() != (output/"replay.wav").read_bytes():
        raise ValueError("Stream and MIDI file produce different PCM")
    report["minimum_margin_ms"] = min(b["margin_ms"] for b in report["blocks"])
    report.update(messages=len(score["messages"]),notes=len(replay["events"]),identical=True)
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--long-first",action="store_true",
                        help="Begin with an uninterrupted 19-word development clause")
    args = parser.parse_args()
    sentences = (LONG_FIRST,*TEXT) if args.long_first else TEXT
    print(json.dumps(check(args.source,args.output,sentences)))
