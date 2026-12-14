# SPDX-License-Identifier: GPL-3.0-only
"""Export predicted acoustics and replay Vocos without the text model."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from inference.models.reading_air import Air, envelope
from inference.models.reading_inhale import condition
from inference.models.vocoder import RATE, STEP
from inference.playback.reading_pauses import PCM_FRAME, resize_pause
from inference.playback.reading_stream import pcm, write


class Capture:
    def __init__(self):
        self.windows = []
        self.edits = []
        self.frames = 0

    def window(self, net, sentence, x, gain, prediction):
        mel, _, pitch, voice, energy = prediction
        source = condition(net.inhale, x, mel, net.inhale_mix)
        seed = int.from_bytes(hashlib.blake2b(sentence.encode(), digest_size=8).digest(), "little")
        self.windows.append(dict(mel=mel, hz=194*(pitch/5).exp(), voicing=voice.sigmoid(),
                                 energy=energy, gain=gain, seed=seed,
                                 breath=source.clamp(-11.51, -4), mix=envelope(x, mel)))
        self.frames += mel.size(1)

    def schedule(self, carried, edits):
        offset = self.frames-self.windows[-1]["mel"].size(1)-carried
        self.edits.extend((int(start+offset), int(stop+offset), int(size))
                          for start, stop, size in edits)


def export(checkpoint, text, output):
    from inference.cli import WORK, expand_ordinals, read_lexicon, stream_audio
    if torch.cuda.is_available():
        raise ValueError("Use CUDA_VISIBLE_DEVICES='' for reproducible CPU export")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state.get("vocoder") != "vocos" or "excitation" in state or "inhale" not in state:
        raise ValueError("Expected a Vocos Anchor or joint acoustic checkpoint")
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    capture = Capture()
    original = b"".join(stream_audio(io.BytesIO(text.encode()), lex, state,
                                    normalize=expand_ordinals, capture=capture))
    if not capture.windows:
        raise ValueError("No speech to export")
    keys = ("air", "vocoder", "vocos_projection", "vocos_tail", "vocos_input_adapter")
    synthesis = {k: state[k] for k in keys if k in state}
    data = dict(rate=RATE, hop=STEP, windows=capture.windows, edits=capture.edits,
                quiet=state.get("waveform_turns", {}).get("quiet", False),
                pcm_sha256=hashlib.sha256(original).hexdigest(), synthesis=synthesis)
    if original != render(data):
        raise ValueError("Saved controls changed the speech")
    torch.save(data, output)


def edit_pauses(raw, edits, quiet):
    position = 0
    for start, stop, size in edits:
        if not position <= start <= stop <= len(raw)//PCM_FRAME or size < 0:
            raise ValueError("Invalid pause schedule")
        yield raw[position*PCM_FRAME:start*PCM_FRAME]
        if size:
            gap = np.frombuffer(raw[start*PCM_FRAME:stop*PCM_FRAME], "<i2")
            yield resize_pause(gap, size*STEP, quiet=quiet).tobytes()
        position = stop
    yield raw[position*PCM_FRAME:]


@torch.inference_mode()
def render(data):
    from inference.cli import vocoder
    if (data["rate"], data["hop"]) != (RATE, STEP):
        raise ValueError("Wrong acoustic clock")
    decoder = vocoder("cpu", data["synthesis"])
    air = Air().eval()
    air.load_state_dict(data["synthesis"]["air"])
    raw = bytearray()
    for part in data["windows"]:
        mel = part["mel"]
        noise = torch.randn(*mel.shape[:2], air.wave.in_channels,
                            generator=torch.Generator().manual_seed(part["seed"]))
        layer = air(part["breath"], noise), part["mix"]
        for block in pcm(mel, decoder, layer, gain=part["gain"]):
            raw.extend(block)
    return b"".join(edit_pauses(raw, data["edits"], data["quiet"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="action", required=True)
    create = mode.add_parser("export")
    create.add_argument("checkpoint", type=Path)
    create.add_argument("text")
    create.add_argument("controls", type=Path)
    play = mode.add_parser("render")
    play.add_argument("controls", type=Path)
    play.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "export":
        export(args.checkpoint, args.text, args.controls)
    else:
        saved = torch.load(args.controls, map_location="cpu", weights_only=True)
        audio = render(saved)
        print("Identical PCM", hashlib.sha256(audio).hexdigest() == saved["pcm_sha256"])
        write([audio], args.output)
