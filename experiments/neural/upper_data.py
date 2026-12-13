#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Find high vowels in intact training clauses and cache top-band acoustic predictions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.inflection_range import WORK, STEP, RATE, VALID, track, load_network
from experiments.neural.register_data import check, VOWELS
from inference.models.control_frames import context, expand
from inference.frontend.clauses import word_features


def extract(work, vocab):
    units = json.loads((work/"clause-units.json").read_bytes())
    for name, spans in sorted(units.items()):
        chapter = int(name.split("-")[0])
        check(dict(id=name, track=chapter, role="inventory"))
        if chapter in VALID:
            continue
        mel = np.load(work/"mel22"/(name+".npy")).astype(np.float32)
        # Prefilter whole clips only. Do not infer pitch from a single spectral peak.
        if ((mel[:, 9:16].max(1) > mel[:, :8].max(1)+1.) & (mel[:, 9:16].max(1) > -4)).sum() < 4:
            continue
        with np.load(work/"control-all"/(name+".npz")) as d:
            wave, idx, labels, onset = (d[k] for k in ("x", "idx", "labels", "onset"))
        times = np.arange(len(mel))*STEP/RATE
        hz = track(wave, 16000, times, 620)
        if (hz > 390).sum() < 4:
            continue
        alternate = verify(wave, times)
        selected = np.floor(times*100).astype(int).clip(0, len(idx)-1)
        vowel = np.array([p[0] in VOWELS for p in labels])[idx[selected]]
        agree = abs(1200*np.log2(hz.clip(min=1)/alternate.clip(min=1))) < 50
        strong = (mel[:, 9:17].max(1) > mel[:, 2:8].max(1)+.5)
        mask = (hz > 390) & agree & vowel & strong
        phones = context(labels.tolist(), onset, vocab)
        for a, b, i, j, words, mark, prev in spans:
            l, r = np.searchsorted(selected, [a, b])
            if mask[l:r].sum() < 4:
                continue
            pos = idx[selected[l:r]]-i
            counts = np.bincount(pos, minlength=j-i)
            features = np.column_stack([phones[i:j], word_features(words, mark, prev)[onset[i:j].cumsum()-1]])
            x = expand(features, counts)
            x = np.insert(x, x.shape[1]-2, 0., axis=1)
            yield name, a, " ".join(words)+mark, x, mel[l:r], hz[l:r], mask[l:r]


def verify(wave, times):
    import parselmouth
    p = parselmouth.Sound(wave.astype(float), 16000).to_pitch_cc(time_step=.01,
                                                                pitch_floor=100, pitch_ceiling=650)
    idx = np.rint((times-p.x1)/p.dx).astype(int).clip(0, p.n_frames-1)
    return p.selected_array["frequency"][idx]


@torch.inference_mode()
def prepare(root):
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    state["hold_top_bin"] = True
    net = load_network(state).cuda()
    rows = []
    for name, a, text, x, y, hz, mask in extract(WORK/"dash-joins", state["vocab"]):
        f = torch.from_numpy(x)[None].cuda()
        valid = torch.ones(f.shape[:2], device=f.device, dtype=torch.bool)
        pitch, _ = net(f, valid, pitch_only=True)
        tone = torch.tensor(hz, device=f.device, dtype=torch.float32)
        f[0, :, -3] = torch.where(tone > 0, 5*(tone.clamp_min(1)/194).log()-pitch[0], 0.)
        mel, _, actual, voice, _ = net(f, valid)
        rows.append((name, a, text, f[0].cpu(), mel[0].cpu(), torch.from_numpy(y),
                     actual[0].cpu(), voice[0].cpu(), torch.from_numpy(mask)))
        if len(rows)%100 == 0:
            print(len(rows), name, flush=True)
    torch.save(rows, root/"upper.pt")
    for fold in range(5):
        batch = [r for r in rows if int(r[0].split("-")[0])%5 == fold]
        values = torch.cat([194*(r[6][r[8]]/5).exp() for r in batch])
        print(fold, len(batch), len(values), torch.histc(values, 6, 390, 630).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    prepare(cli.parse_args().root)
