#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the text stream one utterance at a time and compare SMF replay."""

import argparse
import asyncio
from io import BytesIO
import json
import numpy as np
from pathlib import Path
import sys
from time import perf_counter

from experiments.archive.bank import RATE
from experiments.archive.book_cases import early_releases
from experiments.archive.midi_speech import performance, play_notes
from experiments.archive.speech import PRELUDE, direct_render, read_blocks, read_voice, to_midi

TEXT = ("Good evening.",
        "I left my headphones on the train this morning.",
        "Could you send a message to my smartphone?")


PROSE = (
    "The parcel arrived at half past nine on a wet Thursday morning.",
    "She recognised the handwriting before she saw the name on the label.",
    "Inside the box lay a tiny silver key and a train ticket to Edinburgh.",
    "The date on the ticket was tomorrow.",
    "He made two cups of coffee and went upstairs to look for his passport.",
    "Did you remember to charge the headphones?",
    "The battery on my laptop was nearly flat.",
    "An alert appeared on the screen just as the lights went out.",
    "She connected the spare keyboard to the tablet.",
    "The new software would take at least an hour to install.",
    "The afternoon sunlight fell across a row of empty chairs.",
    "At the end of the platform two children were watching a red balloon.",
    "Nobody seemed to know when the next train was due.",
    "We crossed the footbridge and followed a narrow path along the river.",
    "The smell of fresh bread drifted across the market square.",
    "By midnight the wind had dropped and the boats were perfectly still.",
    "Perhaps we should have stayed a little longer.",
    "On the following morning a letter was waiting on the kitchen table.",
    "Someone had written a telephone number on the back of the envelope.",
    "The last two digits were almost impossible to read.")

LONG_FIRST = ("The ignorance of the early philosophers on these and several other points "
              "served to decrease their credit with me.")


COMMAS = ("On a cold and windy morning, the first train came into view.",
          "The last passenger, however, was still fast asleep.",
          "She packed a warm coat, a pair of gloves, and a small blue umbrella.",
          "When the clouds lifted, we could see the whole valley below.")


def blocks(sentence,model):
    reading = model.get("reading_pause",{})
    ahead = model.get("comma_context",{}).get("width") or bool(
        model.get("comma_duration") or "," in reading.get("weights",{}))
    stream = BytesIO((sentence+"\n").encode())
    for block in read_blocks(stream,model.get("linked_commas",()),model.get("trailing_commas",()),
                             lookahead=ahead,paragraphs=bool(reading.get("paragraph"))):
        if block is not None:
            yield (block[0] if ahead else block).strip()


async def capture(source,sentences=TEXT):
    path = source/"phrase-model.json"
    model = json.loads(path.read_bytes()) if path.exists() else {}
    inputs = [(sentence,list(blocks(sentence,model))) for sentence in sentences]
    start = perf_counter()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,"-m","experiments.archive.speech","--bank",str(source),"--stream",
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
        for sentence,clauses in inputs:
            start = perf_counter()
            proc.stdin.write((sentence+"\n").encode())
            await proc.stdin.drain()
            for clause in clauses:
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
                        timings.append(dict(text=clause,compile_ms=event["compile_ms"],
                                            elapsed_ms=round(1000*(received-start),3),
                                            margin_ms=round(margin,3)))
                        break
                    frame = event["frame"]
                    if frame<end or (messages and frame<messages[-1][0]):
                        raise ValueError("MIDI events out of order")
                    messages.append((frame,event["midi"]))
                start = received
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
    score,report = asyncio.run(asyncio.wait_for(capture(source,sentences),timeout=max(30,len(sentences))))
    midi = output/'experiments.archive.speech.mid'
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
    elapsed = [b["elapsed_ms"] for b in report["blocks"]]
    report["delivery_ms"] = {f"p{q}": round(float(np.percentile(elapsed, q)), 3)
                             for q in (50, 95, 99)}
    report["late_blocks"] = sum(b["margin_ms"] < 0 for b in report["blocks"])
    report.update(messages=len(score["messages"]),notes=len(replay["events"]),identical=True)
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--long-first",action="store_true",
                        help="Begin with an uninterrupted 19-word development clause")
    parser.add_argument("--repeat",type=int,default=1,help="Repeat modern text blocks")
    parser.add_argument("--prose",action="store_true",help="Use twenty distinct new sentences")
    parser.add_argument("--commas",action="store_true",help="Append multi-clause streaming probes")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Expected a positive repetition count")
    sentences = PROSE if args.prose else TEXT
    if args.commas:
        sentences = (*sentences,*COMMAS)
    if args.long_first:
        sentences = (LONG_FIRST,*sentences)
    if args.repeat > 1:
        modern = (*TEXT, "Our e-bike needs a USB charger.",
                  "She downloaded the podcast over Wi-Fi.",
                  "Please share the spreadsheet with the café manager.",
                  "I’ve saved the QR code on my tablet.")
        sentences = (*sentences, *(modern*(args.repeat-1)))
    print(json.dumps(check(args.source,args.output,sentences)))
