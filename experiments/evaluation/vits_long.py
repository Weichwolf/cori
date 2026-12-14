# SPDX-License-Identifier: GPL-3.0-only
"""Export full Piper checkpoints and compare each with the listener's VITS reference."""

import argparse
import json
from pathlib import Path, PosixPath
import random
import shutil
import subprocess
import sys

from scipy.io import wavfile
import torch

from experiments.evaluation.vits_panel import digest, piper_audio, write_manifest
from experiments.evaluation.voice_naturalness import matched
from inference.playback.vits import BASE, HASHES

PROMPTS = {
    "message": "I listened to her voice again before I deleted the message.",
    "evening": "“Are you coming home tonight?” she asked. “I thought you might have forgotten.”",
    "station": "We reached the station just before the first train left.",
    "breath": "The room was quiet, and a little warm air came in through the open window.",
    "garden": "She held her breath. Beyond the garden wall, the last train of the evening was slowing to a halt.",
    "long": ("It was nearly midnight when I heard the key turn in the lock. "
             "For a moment neither of us moved. Then the door swung open, and there was my sister, "
             "still wearing the blue coat I had given her the winter before. "
             "“Did you really think I would forget?” she asked."),
}


def export(root, epoch):
    ckpt, = (root/"checkpoints").glob(f"epoch-{epoch-1:02d}-step-*.ckpt")
    with torch.serialization.safe_globals([PosixPath]):
        state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    if (state["epoch"] != epoch-1 or len(state["optimizer_states"]) != 2 or
            len(state["lr_schedulers"]) != 2 or not all(o["state"] for o in state["optimizer_states"])):
        raise ValueError("Missing optimizer or learning rate state")
    model = root/"onnx"/f"epoch-{epoch}.onnx"
    model.parent.mkdir(exist_ok=True)
    if not model.exists():
        tmp = model.with_suffix(".tmp.onnx")
        subprocess.run([sys.executable, "-m", "piper_tts.train.export_onnx", "--checkpoint", str(ckpt),
                        "--output-file", str(tmp)], check=True)
        tmp.replace(model)
    shutil.copyfile(root/"config.json", model.with_suffix(".onnx.json"))
    print("checkpoint", ckpt, state["global_step"], digest(ckpt), flush=True)
    return model


def audition(root, epoch):
    if (digest(BASE), digest(BASE.with_suffix(".onnx.json"))) != HASHES:
        raise ValueError("Changed listening reference")
    model = export(root, epoch)
    output = root/f"listen-{epoch}"
    output.mkdir()
    (output/"text.json").write_text(json.dumps(PROMPTS, indent=2)+"\n")
    models = {label: piper_audio(path, PROMPTS, output/label, 1.18)
              for label, path in (("reference", BASE), ("candidate", model))}
    write_manifest(output, PROMPTS, models)
    rng = random.Random(1870+epoch)
    key = {}
    for prompt in PROMPTS:
        waves = {label: wavfile.read(output/label/(prompt+".wav"))[1] for label in models}
        key[prompt] = matched(output/prompt, waves, rng)
        print(prompt, {k: round(len(v)/22050, 3) for k, v in waves.items()})
    (output/"key.json").write_text(json.dumps(key, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("epoch", type=int)
    args = cli.parse_args()
    audition(args.root, args.epoch)
