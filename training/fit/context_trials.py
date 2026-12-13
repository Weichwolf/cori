#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train a text-only grammatical role model on the inventory transcripts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, read_lexicon
from inference.frontend.text import WORD, chunks
from inference.frontend.clauses import TOKEN
from inference.models.reading_context import AMBIGUOUS, PAIRS, Context, Roles, windows, NOUN, MODIFIER, BARE, THIRD, PAST
from experiments.evaluation.modern_readings import novel
from training.corpus.control_data import check
from training.corpus.splits import VALID
from experiments.neural.predicted_clock import passages


def tag(work):
    from ufal.udpipe import Model, Sentence
    model = Model.load(str(work/"hard20/english.udpipe"))
    if model is None:
        raise ValueError("Expected the local English EWT tagger")
    records = []
    for name, rows in sorted(json.loads((work/"clause-units.json").read_bytes()).items()):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            continue
        for part in passages(rows):
            sentence = Sentence()
            for _, _, _, _, words, mark, _ in part:
                for word in [*words, mark]:
                    sentence.addWord(word)
            if not model.tag(sentence, ""):
                raise ValueError(f"Cannot tag {name}")
            records.append([name, [(w.form, w.xpostag) for w in sentence.words[1:]]])
    return records


TAGS = dict(NN=NOUN, NNS=NOUN, JJ=MODIFIER, RB=MODIFIER, VB=BARE,
            VBP=BARE, VBZ=THIRD, VBD=PAST, VBN=PAST)
SKIP = AMBIGUOUS | set("have had has do did does is am are were be was been not then as "
                       "so too there here now when where how why".split())


def examples(records):
    def held(name):
        return int(name.split("-")[0]) % 10 == 3
    counts = Counter(w for name, rows in records if not held(name) for w, _ in rows)
    vocab = {w: i+2 for i, (w, n) in enumerate(counts.most_common()) if n >= 5}
    groups = [[], []]
    for name, rows in records:
        inputs = windows([w for w, t in rows], vocab)
        for context, (word, tag) in zip(inputs, rows, strict=True):
            if word not in SKIP and tag in TAGS:
                groups[held(name)].append((context, TAGS[tag]))
    return vocab, [tuple(torch.tensor(v, device="cuda") for v in zip(*g)) for g in groups]


def fit(data, folder, width, seed, steps):
    vocab, ((x, y), (vx, vy)) = data
    torch.manual_seed(seed)
    model = Roles(len(vocab)+2, width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.005, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    best = float("inf")
    for step in range(1, steps+1):
        model.train()
        idx = torch.randint(len(x), (512,), device=x.device)
        batch = x[idx]
        batch = batch.masked_fill((torch.rand_like(batch.float()) < .08) & (batch > 1), 1)
        loss = torch.nn.functional.cross_entropy(model(batch), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps:
            with torch.no_grad():
                logits = model.eval()(vx)
                score = torch.nn.functional.cross_entropy(logits, vy).item()
                accuracy = (logits.argmax(1) == vy).float().mean().item()
            end.record()
            end.synchronize()
            print(width, seed, step, round(score, 4), round(accuracy, 4),
                  round(start.elapsed_time(end)/1000, 2), flush=True)
            if score < best:
                best = score
                torch.save(dict(vocab=vocab, width=width, seed=seed, step=step,
                                weights=model.state_dict()), folder/f"roles{width}-{seed}.pt")


def assess(net, prompts, work):
    data = json.loads(prompts.read_bytes())
    novel(data["cases"], work/"four-books/clips.json")
    total = baseline = 0
    errors = []
    for key, text in data["cases"]:
        tokens = TOKEN.findall(chunks(text))
        words = [w for w in tokens if WORD.fullmatch(w)]
        choices = net(tokens)
        targets = [i for i, word in enumerate(words) if word in PAIRS]
        if sorted(choices) != targets:
            raise ValueError(f"Missing pronunciation for {key}")
        for i, label in zip(targets, data["labels"][key].split(), strict=True):
            default, first, alt, second = PAIRS[words[i]]
            expected = {default: first, alt: second}[label]
            total += 1
            baseline += int(label == default)
            if choices[i] != tuple(expected.split()):
                errors.append((key, words[i]))
    print(prompts.stem, total, "baseline", baseline, "context", total-len(errors), errors)


def combine(work, folder):
    state = torch.load(work/"duet/attention.pt", weights_only=True, map_location="cpu")
    lex = read_lexicon(work/"hard20/pronunciation.dict")
    for w, (_, a, _, b) in PAIRS.items():
        if tuple(a.split()) != state["pronunciations"].get(w, lex[w]):
            raise ValueError(f"Different default for {w}")
        if set(b.split())-state["vocab"].keys():
            raise ValueError(f"Unsupported phone for {w}")
    models = []
    vocab = None
    for path in sorted(folder.glob("roles*.pt")):
        model = torch.load(path, weights_only=True, map_location="cpu")
        if models and model["vocab"] != vocab:
            raise ValueError("Incompatible context vocabularies")
        vocab = model["vocab"]
        models.append((model["width"], model["weights"]))
    if not models:
        raise ValueError("Missing role models")
    state["roles"] = dict(vocab=vocab, models=models)
    net = Context(state["roles"]).eval()
    torch.save(state, folder/"attention.pt")
    for name in ("context", "context-check"):
        assess(net, Path(f"experiments/protocols/modern-{name}.json"), work)


def listen(work, folder):
    """Freeze both text-only readers before opening validation recordings."""
    import numpy as np
    from scipy.signal import resample_poly
    from inference.playback.wav import write_pcm
    from experiments.evaluation.listening_pairs import normalize
    from experiments.evaluation.modern_readings import render

    cases, cuts = [], []
    for name, units in json.loads((work/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            for a, b, _, _, words, mark, _ in units:
                if not AMBIGUOUS.isdisjoint(words):
                    cases.append((f"q{len(cases)}", " ".join(words)+mark))
                    cuts.append((name, a, b))
    out = folder/"listen"
    lex = read_lexicon(work/"hard20/pronunciation.dict")
    render("attention", work/"duet", out/"duet", lex, cases)
    render("attention", folder, out/"context", lex, cases)
    for (key, text), (name, a, b) in zip(cases, cuts, strict=True):
        with np.load(work/"control-all"/(name+".npz")) as row:
            original = row["x"][a*160:b*160].astype(float)
        path = out/(key+".wav")
        write_pcm(resample_poly(original, 441, 320), path, 22050)
        parts = [normalize(path)]
        for version in ("duet", "context"):
            parts.extend([np.zeros(11025), normalize(out/version/path.name)])
        write_pcm(np.concatenate(parts), path, 22050)
        print(key, name, text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--work", type=Path, default=WORK)
    cli.add_argument("--listen", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    data = examples(tag(args.work))
    print(len(data[0]), [len(g[0]) for g in data[1]], flush=True)
    for width in (32, 64):
        for seed in (329, 330):
            fit(data, args.output, width, seed, 1200)
    combine(args.work, args.output)
    if args.listen:
        listen(args.work, args.output)
