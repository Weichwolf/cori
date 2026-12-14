# SPDX-License-Identifier: GPL-3.0-only
"""Incremental UTF-8 input and bounded vocoder overlap for neural readings."""

import codecs
import re
import shutil
import subprocess
import sys
import wave

import numpy as np

from inference.frontend.text import WORD, chunks
from inference.frontend.lexicon import TITLE_BEFORE_PERIOD
from inference.models.vocoder import RATE, STEP

BOUNDARY = re.compile(r"""[.!?]+["'’”)]*(?=\s)|\n""")
TERMINAL = re.compile(r"""[.!?]+["'’”)]*$""")
BLOCK = 48
CONTEXT = 20
# Middle half of non-paragraph gaps in the training chapters, in milliseconds.
GAPS = {".": (780, 1240), "?": (403, 860), "!": (260, 513), ",": (190, 450),
        ";": (400, 590), ":": (450, 625)}


def trailing_frames(text, predicted, lead):
    """Bound the final silence estimate when the next word is not yet known."""
    end = text.rstrip().rstrip("\"'’”)]")[-1:]
    if end not in GAPS:
        return max(16, min(58, round(predicted)))
    low, high = (round(ms*RATE/(1000*STEP)) for ms in GAPS[end])
    return max(1, max(low, min(high, round(predicted)+lead))-lead)


def cut(text, limit, *, tag_gaps=False, inverted=False):
    """Wait for whitespace after punctuation and protect split words and titles."""
    stop = len(text)
    for match in BOUNDARY.finditer(text):
        if match.group() == "." and TITLE_BEFORE_PERIOD.search(text[:match.start()]):
            continue
        if tag_gaps and match.group()[0] in "?!" and match.group()[-1] in '"”':
            # Keep the reporting clause with its quotation. Wait for up to
            # two complete words, bounded by a newline or 32 characters.
            from inference.models.reading_dialogue import attribution, inverted_length
            tail = text[match.end():match.end()+32]
            line = tail.partition("\n")[0]+(" " if "\n" in tail else "")
            words = re.findall(r"[a-z]+(?=[^a-z])", line.lower())
            if len(words) < 2 and len(tail) < 32 and "\n" not in tail:
                break
            # Two words suffice to defer the cut. Confirm the subject on the full clause.
            if attribution(words) or (inverted and inverted_length(words, partial=True)):
                continue
        stop = match.end()
        break
    # A long sentence can be segmented earlier at a natural clause break.
    tokens = list(re.finditer(r"\S+", text[:stop]))
    if len(tokens) > limit:
        choices = [t.end() for t in tokens[:limit] if t.group().endswith((",", ";", ":"))]
        return choices[-1] if choices else tokens[limit-1].end()
    return stop if stop < len(text) or text.endswith("\n") else None


def sentence_windows(stream, limit=48, *, tag_gaps=False, paragraphs=False, layout=False,
                     inverted=False, peek=False):
    """Yield a sentence and an optional successor already available in the input buffer."""
    if limit < 1:
        raise ValueError("Invalid word limit")
    decode = codecs.getincrementaldecoder("utf-8")()
    pending = ""
    newlines = 0
    read = getattr(stream, "read1", stream.read)
    while True:
        raw = read(4096)
        pending += decode.decode(raw, final=not raw)
        while (end := cut(pending, limit, tag_gaps=tag_gaps, inverted=inverted)) is not None:
            raw_piece, pending = pending[:end], pending[end:]
            piece = raw_piece.strip()
            spoken = bool(WORD.search(chunks(piece)))
            sentence = ("\n"*newlines if paragraphs and newlines >= 2 else "")+piece
            if spoken:
                newlines = 0
            newlines = min(3 if layout else 2, newlines+raw_piece.count("\n"))
            pending = pending.lstrip(" \t\r")
            if spoken:
                following = ""
                if peek and pending and not (paragraphs and newlines >= 2) and not pending.startswith("\n"):
                    next_end = cut(pending, limit, tag_gaps=tag_gaps, inverted=inverted)
                    terminal = TERMINAL.search(pending)
                    complete = terminal and not TITLE_BEFORE_PERIOD.search(pending[:terminal.start()])
                    if next_end is not None or complete or not raw:
                        next_piece = pending[:next_end].strip()
                        if WORD.search(chunks(next_piece)):
                            following = next_piece
                yield sentence, following
        if not raw:
            if WORD.search(chunks(pending)):
                yield ("\n"*newlines if paragraphs and newlines >= 2 else "")+pending.strip(), ""
            return
        if len(pending) > 16384:
            raise ValueError("Input token too long")


def sentences(stream, limit=48, *, tag_gaps=False, paragraphs=False, layout=False, inverted=False):
    for sentence, _ in sentence_windows(stream, limit, tag_gaps=tag_gaps, paragraphs=paragraphs,
                                       layout=layout, inverted=inverted):
        yield sentence


def blocks(mel, decoder, size=BLOCK, layer=None, gain=None):
    """Discard each halo so convolutional padding is audible only at true endpoints."""
    if size < 1:
        raise ValueError("Invalid block size")
    context = getattr(decoder, "context", CONTEXT)
    length = mel.shape[1]
    for start in range(0, length, size):
        end = min(length, start+size)
        left = max(0, start-context)
        right = min(length, end+context)
        region = mel[:, left:right]
        audio = decoder.decode_at(region, left) if hasattr(decoder, "decode_at") else decoder(region)
        chunk = audio[:, (start-left)*STEP:(end-left)*STEP]
        if layer is not None:
            from inference.models.reading_air import blend
            chunk = blend(chunk, layer, start*STEP)
        if gain is not None:
            chunk = chunk*gain[start*STEP:end*STEP]
        yield chunk[0]


def pcm(mel, decoder, layer=None, *, gain=None):
    length = mel.shape[1]*STEP
    edge = np.linspace(0, 1, round(.005*RATE), dtype=np.float32)
    offset = 0
    for block in blocks(mel, decoder, layer=layer, gain=gain):
        samples = block.cpu().numpy().copy()
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite speech signal")
        if offset == 0:
            samples[:len(edge)] *= edge
        offset += len(samples)
        if offset == length:
            samples[-len(edge):] *= edge[::-1]
        yield np.rint(np.clip(samples, -1, 1)*32000).astype("<i2").tobytes()


def write(blocks, output, *, playback=False):
    """Play PCM16, write it to stdout, or save a WAV for an explicit path."""
    if output is None and (playback or sys.stdout.isatty()):
        if player := shutil.which("paplay"):
            cmd = [player, "--raw", "--channels=1", "--format=s16le", f"--rate={RATE}"]
        elif player := shutil.which("aplay"):
            cmd = [player, "-q", "-t", "raw", "-c", "1", "-f", "S16_LE", "-r", str(RATE)]
        elif player := shutil.which("ffplay"):
            cmd = [player, "-nodisp", "-autoexit", "-loglevel", "error", "-f", "s16le",
                   "-ar", str(RATE), "-ch_layout", "mono", "-i", "-"]
        else:
            raise ValueError("Install a PCM player (paplay, aplay or ffplay), use -o - for raw PCM, "
                             "or use -o FILE to save a WAV")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as process:
            for block in blocks:
                process.stdin.write(block)
                process.stdin.flush()
        if process.returncode:
            raise ValueError("Playback failed. Use -o to save a WAV")
    elif output is None or str(output) == "-":
        for block in blocks:
            sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output), "wb") as dest:
            dest.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for block in blocks:
                dest.writeframesraw(block)
