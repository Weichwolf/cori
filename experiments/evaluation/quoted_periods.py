# SPDX-License-Identifier: GPL-3.0-only
"""Compare period gaps before quoted continuations on verified book panels."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.willows_score import verified_render
from experiments.neural.turn_score import spans
from inference.models.vocoder import STEP
from inference.frontend.clauses import clauses
from inference.models.reading_turns import enabled, seams


def selected(text):
    ends = np.cumsum([len(words) for words, _ in clauses(text, complete=True)])
    return {int(ends[r[0]]): bool(r[1][4]) for r in seams(text) if enabled(r, {"quoted_periods": True})}


def collect(root, edition):
    frozen = root/(edition+"-frozen")
    texts = json.loads((frozen/"text.json").read_bytes())
    scores = json.loads((root/(edition+"-scored")/"scores.json").read_bytes())
    if verified_render(frozen, texts) != scores["models"] or scores["models"] != [
            "baseline", "fixed", "context", "splice"]:
        raise ValueError("Expected the four matched readers")
    for key in texts:
        def spoken(model):
            _, active, pcm, _, _ = spans(frozen/model, key, 1)
            return pcm.reshape(-1, STEP)[active]

        if not np.array_equal(spoken("baseline"), spoken("splice")):
            raise ValueError(f"Speech PCM changed in {key}")
    for row in scores["results"]:
        key = row["key"]
        wanted = selected(texts[key][2])
        for gap in row["sentence_gaps"]:
            if gap["at"] not in wanted:
                if len({v["ms"] for v in gap["values"]}) != 1:
                    raise ValueError(f"Unexpected timing change in {key}")
                continue
            if gap["values"][2]["ms"] != gap["values"][3]["ms"]:
                raise ValueError("Different neural and spliced gap lengths")
            yield dict(key=key, quoted=wanted.pop(gap["at"]), **gap)
        if wanted:
            raise ValueError("Incomplete gap coverage")


def summary(rows, *, last="splice"):
    keys = np.array([r["key"] for r in rows])
    print(len(keys), "gaps in", len(set(keys)), "passages")
    rng = np.random.default_rng(1211)
    for field in ("ms", "quiet30"):
        data = np.array([[g[field] for g in [r["target"], *r["values"]]] for r in rows])
        errors = abs(data[:, 1:]-data[:, :1])
        print(field, "median", np.median(data, 0).round(1), "MAE", errors.mean(0).round(1))
        means = np.stack([errors[keys == k].mean(0) for k in np.unique(keys)])
        delta = means[:, 2:3]-means[:, [0, 1, 3]]
        draws = rng.integers(len(means), size=(10000, len(means)))
        ci = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
        print(f"context minus baseline, fixed, {last}", np.vstack([delta.mean(0), ci]).round(1))
        print("improved passages", (delta < 0).sum(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    pooled = []
    for edition in ("moving-pictures", "secret-agent", "scarlet-letter"):
        rows = list(collect(root, edition))
        print(edition)
        if rows:
            summary(rows)
        pooled.extend(rows)
    (root/"gaps.json").write_text(json.dumps(pooled, indent=2))
    for quoted in (True, False, None):
        print("preceding word quoted", quoted)
        subset = [row for row in pooled if quoted is None or row["quoted"] == quoted]
        if subset:
            summary(subset)
