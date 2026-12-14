# SPDX-License-Identifier: GPL-3.0-only
"""Refit timing and dialogue heads, then reconstruct the selected Cori checkpoints."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from training.fit import inverted_trials
from experiments.neural import acoustic_boundaries, vocos_harmonics
from experiments.neural import continuous_periods, quoted_periods, reader_comparison, restored_turns
from experiments.neural.turn_register import attributed_rows, fit_packed, pack
from inference.cli import WORK
from inference.models.reading_turn_register import CUES
from inference.readers import DEFAULT, HIFI, TIMING, DIALOGUE, SELECTED


SOURCES = {
    WORK/"cadence-joint/ending/attention.pt": "976e59f97b6f54251ae46a3d9198c4670b6e08b64e05c44a9b8593357a735227",
    Path("local/inventory-bands/fit/upper/573/neural.pt"): "3b0733e16245dde716a6b138734dccf8e9fe933070767f057e946902d23d52cf",
    WORK/"catalog-92/sources/secret-agent-v2/word-balance/intervals/ordinary.pt":
        "ebf5ec699091c2f67dd104bda2eb70dc243d04d7c474ebc3c2ed0f4302319725",
    Path("local/restored-turns/data.pt"): "48086d865343886d529a23bf6592b8f7212a87243b9f0223f38ca3596cbbc63c",
    Path("local/restored-turns/controls.pt"): "b28d0ea53d44557549ef81f1e58bcfb9caed90e7e7dbfbbe069b505d34faae1f",
}


def check(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch in {path}")


def verify(root, install=None):
    for name, digest in SELECTED.items():
        check(root/f"{name}.pt", digest)
        print(name, digest)
    if install:
        install.mkdir(exist_ok=True, parents=True)
        for name in SELECTED:
            with NamedTemporaryFile(dir=install, delete=False) as tmp:
                tmp.write((root/f"{name}.pt").read_bytes())
            Path(tmp.name).replace(install/f"{name}.pt")


def rebuild(root):
    torch.set_num_threads(1)
    for path, digest in SOURCES.items():
        check(path, digest)
    root.mkdir(parents=True, exist_ok=False)
    folder = Path("local/restored-turns")
    inverted_trials.run(Path("local/relative-train"), root/"inverted")
    parent = root/"inverted/attention.pt"
    combined = root/"combined-573.pt"
    acoustic_boundaries.compose(Path("local/inventory-bands/fit/upper/573/neural.pt"),
                                WORK/"catalog-92/sources/secret-agent-v2/word-balance/intervals/ordinary.pt",
                                combined, base=parent)
    vocos_harmonics.run(argparse.Namespace(output=root/"projection", parent=combined, reader_inputs=True,
                                          steps=1200, seeds=[853], split_projection=False, anchor_spectrum=[.35]))
    anchor = root/"projection/anchor-0.35-853/attention.pt"
    quoted_periods.fit(WORK/"catalog-92/sources", parent, root/"heads")
    continuous_periods.package(parent, root/"heads", root)
    rows = attributed_rows(torch.load(folder/"data.pt", weights_only=True), folder/"controls.pt")
    train, dev, test = restored_turns.folds(rows)[1:]
    fit_packed(anchor, root/"turn", pack(train, attributed=True), pack(dev, attributed=True),
               pack(test, attributed=True), [("cue", 7+2*len(CUES), 16)])
    s = torch.load(root/"turn/cue.pt", weights_only=True, map_location="cpu")
    s["word_accents"]["turn_register"]["carry"] = True
    torch.save(s, root/"carry.pt")
    reader_comparison.prepare(root/"quiet/neural.pt", anchor, root/"carry.pt", root)
    (root/f"{HIFI}.pt").write_bytes(parent.read_bytes())
    for name, label in ((TIMING, "quiet"), (DEFAULT, "anchor"), (DIALOGUE, "carry")):
        src = root/label/"neural.pt"
        (root/f"{name}.pt").write_bytes(src.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        rebuild(args.root)
    verify(args.root, WORK/"neural" if args.install else None)
