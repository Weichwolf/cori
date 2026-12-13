#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit upper-register activation on ordinary and projected text-only readings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_probe import WORK, frame_inputs, read_lexicon, load_network, vocoder, RATE
from experiments.neural.transition_playback import blend, texture, write_pcm
from experiments.evaluation.modern_readings import novel
from inference.models.reading_relative import envelope


@torch.inference_mode()
def audit(folder, state, upper, cases):
    folder.mkdir()
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    base = load_network(state).cuda()
    state["upper"] = upper
    net = load_network(state).cuda()
    decoder = vocoder("cuda", state)
    torch.save(state, folder/"attention.pt")
    rows = {}
    for key, text in cases:
        f = frame_inputs(base, text, lexicon, state).cuda()
        mask = torch.ones(f.shape[:2], dtype=torch.bool, device=f.device)
        mel, _, pitch, voice, _ = base(f, mask)
        revised = net(f, mask)[0]
        hz = 194*(pitch[0]/5).exp()
        active = (voice[0] > 0) & (f[0, :, 2] != state["vocab"]["#"])
        air = texture(base, text, f, mel)
        gain = envelope(text, f, state["relative"])
        outputs = []
        for label, z in (("parent", mel), ("upper", revised)):
            signal = blend(decoder(z), air)[0]
            if gain is not None:
                signal = signal*gain
            wave = signal.cpu().numpy()
            write_pcm(wave, folder/f"{key}-{label}.wav", RATE)
            outputs.append(wave)
        np.save(folder/f"{key}.npy", f[0].cpu().numpy())
        rows[key] = dict(text=text, peak=hz[active].max().item(), frames=int(active.sum()),
                         upper=int(((hz > 398) & active).sum()), high=int(((hz > 420) & active).sum()),
                         same=bool(np.array_equal(*outputs)))
    (folder/"report.json").write_text(json.dumps(rows, indent=2))
    print(folder, len(rows), max(r["peak"] for r in rows.values()),
          {k:sum(r[k] for r in rows.values()) for k in ("frames", "upper", "high", "same")},
          [k for k,r in rows.items() if not r["same"]], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("direct", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    cases = [(f"{key}-{k}", text) for key in ("calls", "modes", "inflection")
             for k, text in json.loads(Path(f"experiments/protocols/modern-{key}.json").read_bytes())["cases"]]
    novel(cases, WORK/"dash-joins/four-books/clips.json")
    upper = torch.load(args.root/"large-771.pt", weights_only=True)
    for name, folder in (("ordinary", WORK/"inverted"), ("boosted", args.direct)):
        state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
        if name == "boosted":
            state["style"]["modes"]["pitch_gain"] = 2.5
        audit(args.root/name, state, upper, cases)
