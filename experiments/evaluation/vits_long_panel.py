# SPDX-License-Identifier: GPL-3.0-only
"""Freeze all VITS checkpoints from text before inspecting any held recordings."""

import argparse
import json
from pathlib import Path

from experiments.evaluation.vits_matched import report
from experiments.evaluation.vits_panel import alignment_input, piper_audio, verify_frozen, write_manifest
from experiments.evaluation.willows_panel import panel
from inference.cli import WORK
from inference.playback.vits import BASE
from training.corpus.realign_book import realign


PANELS = {
    "secret-agent": ("secret-agent-v2", "vits-inventory-replication",
                     Path("local/vits-inventory-replication/secret-new-reference")),
    "seacole": ("seacole", "vits-text-prior", Path("local/vits-text-prior/seacole-reference")),
}


def run(root, stage, epochs, control=None):
    models = {"parent": BASE, **{f"epoch{epoch}": root/"onnx"/f"epoch-{epoch}.onnx" for epoch in epochs}}
    pairs = [("parent", label) for label in list(models)[1:]]
    if control:
        for epoch in epochs:
            models[f"control{epoch}"] = control/"onnx"/f"epoch-{epoch}.onnx"
            pairs.append((f"control{epoch}", f"epoch{epoch}"))
    directory = root/(("paired-" if control else "held-")+"-".join(map(str, epochs)))
    cases = {}
    for edition, (name, protocol, _) in PANELS.items():
        book = WORK/"catalog-92/sources"/name/"book.txt"
        cases[edition] = panel(book, edition, Path("experiments/protocols")/f"{edition}-{protocol}.json")
        frozen = directory/edition/"frozen"
        if stage == "freeze":
            frozen.mkdir(parents=True)
            data = cases[edition]
            (frozen/"text.json").write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
            texts = {key: row[2] for key, row in data.items()}
            configs = {label: piper_audio(path, texts, frozen/label, 1.18) for label, path in models.items()}
            write_manifest(frozen, data, configs)
        manifest = verify_frozen(frozen, cases[edition])
        if list(manifest["models"]) != list(models):
            raise ValueError("Unexpected panel")
        print("Verified", edition, len(cases[edition]), list(models), flush=True)
    if stage != "freeze":
        folder = directory/stage
        inputs = folder/"alignment-input"
        if not inputs.exists():
            alignment_input(inputs, folder/"frozen", PANELS[stage][-1], cases[stage])
        if not (folder/"aligned/grids").exists():
            realign([inputs], WORK/"hard20/pronunciation.dict", folder/"aligned",
                    WORK/"tooling/models/pretrained_models", {})
        result = report(folder, pairs, 1801)
        (folder/"scores.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(stage, len(result["passages"]), result["common_words"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("freeze", *PANELS))
    cli.add_argument("epochs", type=int, nargs="+")
    cli.add_argument("--control", type=Path, help="Include matched epochs from the original window run")
    run(**vars(cli.parse_args()))
