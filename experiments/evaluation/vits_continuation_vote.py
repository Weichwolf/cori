# SPDX-License-Identifier: GPL-3.0-only
"""Freeze and score one predeclared, two-sided listener comparison."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import secrets

from experiments.evaluation.listening_web.__main__ import connect, matched_waves
from experiments.evaluation.vits_panel import digest, piper_audio, write_manifest
from inference.playback.vits import BASE, HASHES

PANEL = "vits-continuation-72"
TEXT = Path("experiments/protocols")/(PANEL+".json")
MODELS = {
    "full-1042": (BASE, HASHES),
    "window24576-e36": (Path("local/vits-long/onnx/epoch-36.onnx"),
                        ("c0a26190cfd314f2cc0da59f5f25856eaea30a2dd9250404e06aad64b96c50b9",
                         "99981d51c681eb6dd02d92721ce4b29051725dca0ce3efe00fcd8900501893c6")),
}
DB = Path("local/listening-page/listening.sqlite")
ROOT = Path("local")/PANEL


def prompts():
    groups = json.loads(TEXT.read_bytes())
    texts = {f"{group}-{i:02}": text for group, items in groups.items() for i, text in enumerate(items)}
    if len(groups) != 6 or any(len(items) != 12 for items in groups.values()) or len(set(texts.values())) != 72:
        raise ValueError("Expected six sets of twelve distinct passages")
    return texts


def freeze():
    texts = prompts()
    ROOT.mkdir()
    (ROOT/"text.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2)+"\n")
    configs = {}
    for name, (path, expected) in MODELS.items():
        if (digest(path), digest(path.with_suffix(".onnx.json"))) != expected:
            raise ValueError("Unexpected model")
        configs[name] = piper_audio(path, texts, ROOT/name, 1.18)
    write_manifest(ROOT, texts, configs)


def enqueue():
    manifest = json.loads((ROOT/"frozen.json").read_bytes())
    texts = prompts()
    if json.loads((ROOT/"text.json").read_bytes()) != texts:
        raise ValueError("Text changed")
    for name, (_, (weights, config)) in MODELS.items():
        if manifest["models"][name] != dict(weights=weights, config=config, noise_scale=0.,
                                             noise_w_scale=0., sentence_silence=.4, length_scale=1.18):
            raise ValueError("Changed inference configuration")
    order = list(texts)
    rng = secrets.SystemRandom()
    rng.shuffle(order)
    rows = []
    for key in order:
        a, b = rng.sample(list(MODELS), 2)
        files = [f"{model}/{key}.wav" for model in (a, b)]
        if any(digest(ROOT/f) != manifest["files"][f] for f in files):
            raise ValueError("Changed reading")
        clips = matched_waves(*(ROOT/f for f in files))
        ids = sorted(hashlib.sha256(wave).hexdigest() for wave in clips)
        if ids[0] == ids[1]:
            raise ValueError("Identical readings")
        rows.append((secrets.token_hex(16), ":".join(ids), PANEL, key, a, b, *clips))
    with connect(DB) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM trial WHERE panel=?", (PANEL,)).fetchone():
            raise ValueError("Panel already queued")
        db.executemany("INSERT INTO trial (id,fingerprint,panel,pair,a_model,b_model,a_wav,b_wav) "
                       "VALUES (?,?,?,?,?,?,?,?)", rows)


def summarize(rows):
    from scipy.stats import binomtest

    if Counter(key for key, *_ in rows) != Counter(prompts().keys()):
        raise ValueError("Missing or duplicated prompt")
    counts = Counter()
    for _, a, b, choice in rows:
        if {a, b} != set(MODELS):
            raise ValueError("Unexpected pair")
        if choice in ("a", "a_good", "b", "b_good"):
            counts[a if choice.startswith("a") else b] += 1
        elif choice in (None, "tie", "both_bad"):
            counts[choice or "pending"] += 1
        else:
            raise ValueError("Unexpected vote")
    if counts["pending"]:
        return dict(pending=counts["pending"])
    total = sum(counts[k] for k in MODELS)
    result = dict(counts={k: counts[k] for k in (*MODELS, "tie", "both_bad")}, decisive=total)
    if total:
        test = binomtest(counts["window24576-e36"], total)
        result.update(continuation_share=test.statistic, exact_interval=list(test.proportion_ci()),
                      two_sided_p=test.pvalue)
    return result


def score():
    with connect(DB) as db:
        rows = db.execute("SELECT pair,a_model,b_model,choice FROM trial LEFT JOIN vote ON id=trial_id "
                          "WHERE panel=?", (PANEL,)).fetchall()
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = dict(freeze=freeze, enqueue=enqueue, score=score)
    cli.add_argument("stage", choices=stages)
    stages[cli.parse_args().stage]()
