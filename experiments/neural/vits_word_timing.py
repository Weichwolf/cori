# SPDX-License-Identifier: GPL-3.0-only
"""Fit a deterministic VITS duration predictor with audited word timing."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path, PosixPath
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.spectral_clock import digest
from experiments.neural.vits_text_prior import load_model
from inference.models.vocoder import RATE, STEP
from training.corpus.control_data import check
from training.corpus.splits import VALID
from training.corpus.vits_data import utterances

SEEDS = (931, 932)
ARMS = ("tokens", "word-gaps")
SEPARATORS = set(" ^$\".,;:!?()—–")
PROSODY = set("_ˈˌːˑʲ")


def word_groups(symbols):
    """Give each spoken span an odd group and each intervening gap an even group."""
    spans, lexical = [], []
    for index, symbol in enumerate([*symbols, "$"]):
        if symbol in SEPARATORS:
            if lexical:
                spans.append(lexical)
                lexical = []
        elif symbol != "_":
            lexical.append(index)
    groups = torch.zeros(len(symbols), dtype=torch.long)
    for word, span in enumerate(spans, 1):
        groups[span[0]:span[-1]+1] = 2*word-1
        groups[span[-1]+1:] = 2*word
    return groups, ["".join(symbols[index] for index in span if symbols[index] not in PROSODY)
                    for span in spans]


def similar_phone_sequence(connected, isolated):
    if not connected or not isolated:
        return False
    changes = sum(max(i2-i1, j2-j1) for tag, i1, i2, j1, j2 in
                  SequenceMatcher(None, connected, isolated, autojunk=False).get_opcodes() if tag != "equal")
    return changes <= min(2, max(1, len(isolated)//3))


def alignment_sources(root):
    sources = root/"catalog-92/sources"
    original = root/"dash-joins"
    secret = sources/"secret-agent-v2/inventory"
    seacole = sources/"seacole/inventory"
    return {0: original, 1: original, 2: original, 3: original, 5: secret, 7: seacole}


def recorded_groups(data, start, end, first, last, count):
    labels, onset = data["labels"], data["onset"]
    ids = data["idx"][start:end]
    positions = np.arange(len(ids))
    active = (ids >= first) & (ids < last)
    eligible = np.flatnonzero(active)
    phones = ids[eligible]
    voiced = labels[phones] != "#"
    groups = onset[first:last].cumsum()-1
    ends = [0]
    for word in range(count):
        word_frames = positions[eligible[voiced & (groups[phones-first] == word)]]
        if not len(word_frames) or word_frames[0] < ends[-1]:
            return None
        ends.extend((word_frames[0], word_frames[-1]+1))
    ends.append(end-start)
    if len(ids) != end-start or groups[-1] != count-1:
        return None
    return torch.from_numpy(np.diff(ends)).float()*(RATE/(100*STEP))


def verify_alignment_parent(parent, alignment_parent, expected):
    if digest(parent) == expected:
        return
    if alignment_parent is None or digest(alignment_parent) != expected:
        raise ValueError("Pass the original checkpoint that produced the frozen alignments")
    with torch.serialization.safe_globals([PosixPath]):
        original = torch.load(alignment_parent, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        related = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    mean_projection = {"model_g.enc_p.proj.weight", "model_g.enc_p.proj.bias"}
    if original.keys() != related.keys() or any(
            not torch.equal(original[key], related[key]) for key in original if key not in mean_projection):
        raise ValueError("Cached text features and clock do not belong to this VITS reader")


class WordLabels:
    """Map cached eSpeak tokens to audited speech and gap spans."""

    def __init__(self, source, voice_config):
        from piper_tts.phonemize_espeak import EspeakPhonemizer

        config = json.loads(voice_config.read_text())
        self.phones = {index: symbol for symbol, ids in config["phoneme_id_map"].items()
                       for index in ids if len(ids) == 1}
        self.phonemizer = EspeakPhonemizer()
        self.voice = config["espeak"]["voice"]
        self.isolated = lru_cache(maxsize=None)(self.isolate)
        self.sources = alignment_sources(source)
        self.clauses = {folder: json.loads((folder/"clause-units.json").read_text())
                        for folder in set(self.sources.values())}

    def isolate(self, word):
        return "".join(phone for sentence in self.phonemizer.phonemize(self.voice, word)
                       for phone in sentence if phone not in SEPARATORS|PROSODY)

    def __call__(self, item, ids):
        key, clip, track = (item[field] for field in ("id", "clip", "track"))
        check(dict(track=track, id=clip, role="inventory"))
        prefix, _, offset = key.rpartition("-")
        if track in VALID or prefix != clip:
            raise ValueError(f"Unexpected inventory segment {key}")
        start = int(offset)
        folder = self.sources[track//100]
        parts = next((p for p in utterances(self.clauses[folder][clip]) if p[0][0] == start), None)
        if parts is None:
            raise ValueError(f"Missing original clause {key}")
        end = parts[-1][1]
        words = [word for part in parts for word in part[4]]
        text = " ".join(" ".join(part[4])+part[5] for part in parts)
        if text != item["text"] or item["last_sample"]-item["first_sample"] != 441*(end-start):
            raise ValueError(f"Original clause disagrees with inventory cut {key}")
        mapping, pronounced = word_groups([self.phones[token] for token in ids.tolist()])
        if len(pronounced) != len(words):
            return None, "word_count"
        support = torch.tensor([similar_phone_sequence(got, self.isolated(word))
                                for got, word in zip(pronounced, words, strict=True)])
        if 4*support.sum() < 3*len(words):
            return None, "pronunciation_support"
        with np.load(folder/"control-all"/f"{clip}.npz") as source:
            targets = recorded_groups(source, start, end, parts[0][2], parts[-1][3], len(words))
        if targets is None or (torch.bincount(mapping, minlength=len(targets)) < 1).any():
            return None, "reference_clock"
        groups = torch.zeros(len(targets), dtype=torch.bool)
        groups[1::2] = support
        groups[2:-1:2] = support[:-1] & support[1:]
        return dict(mapping=mapping, targets=targets, support=groups), None


def cached_targets(args):
    from piper_tts.train.vits.utils import get_cache_id

    cache = torch.load(args.aligned, map_location="cpu", weights_only=True, mmap=True)
    verify_alignment_parent(args.parent, args.alignment_parent, cache["parent"])
    manifest = json.loads((args.data/"inventory.json").read_text())
    if digest(args.data/"inventory.json") != cache["source"] or manifest["sample_rate"] != RATE:
        raise ValueError("Expected the inventory bound to the frozen alignment cache")
    entries = {row["id"]: (i, row) for i, row in enumerate(manifest["train"], 1)}
    if len(entries) != len(manifest["train"]):
        raise ValueError("Duplicate inventory identifiers")
    labels = WordLabels(args.source, args.voice)
    reasons = [Counter(), Counter()]
    output = [[], []]
    for fold, group in enumerate(cache["folds"]):
        for row in group:
            number, item = entries[row["id"]]
            trace = item["track"]
            if trace != row["track"]:
                raise ValueError(f"Unexpected frozen alignment {row['id']}")
            text = item["text"]
            cache_key = get_cache_id(number, text)
            if (args.piper_cache/f"{cache_key}.txt").read_text() != text:
                raise ValueError(f"Piper cache text changed for {row['id']}")
            ids = torch.load(args.piper_cache/f"{cache_key}.phonemes.pt", map_location="cpu", weights_only=True)
            count = len(ids)
            if count != len(row["hidden"]):
                raise ValueError(f"Token count changed in Piper cache for {row['id']}")
            targets, reason = labels(item, ids)
            if reason:
                reasons[fold][reason] += 1
                continue
            durations = row["aligned"].bincount(minlength=count)
            if len(durations) != count or (durations < 1).any():
                raise ValueError(f"Missing frozen token in {row['id']}")
            output[fold].append(dict(id=row["id"], track=trace, hidden=row["hidden"],
                                     mas=durations, **targets))
    if any(not group for group in output):
        raise ValueError("Expected matched fitting and validation labels")
    if {row["track"] for row in output[0]} & {row["track"] for row in output[1]}:
        raise ValueError("Validation chapters overlap fitting")
    return output, reasons


def batch(rows, device, *, token_key="mas"):
    lengths = torch.tensor([len(row[token_key]) for row in rows], device=device)
    word_lengths = torch.tensor([len(row["targets"]) for row in rows], device=device)
    fields = [pad_sequence([row[key] for row in rows], batch_first=True).to(device)
              for key in ("hidden", token_key, "mapping", "targets", "support")]
    hidden, mas, mapping, targets, support = fields
    valid = torch.arange(mas.size(1), device=device) < lengths[:, None]
    units = torch.arange(targets.size(1), device=device)
    keep = (units < word_lengths[:, None]) & support
    lexical = keep & (units%2 == 1)
    gaps = keep & (units%2 == 0) & (units > 0) & (units < word_lengths[:, None]-1)
    return hidden.transpose(1, 2), mas, mapping, targets, valid, lexical, gaps


def block_sum(counts, mapping, targets, valid):
    return torch.zeros_like(targets).scatter_add(1, mapping, counts*valid)


def average(error, mask):
    return (error*mask).sum()/mask.sum().clamp_min(1)


def measure(counts, pack):
    _, mas, mapping, targets, valid, words, gaps = pack
    actual = block_sum(counts, mapping, targets, valid)
    ms = 1000*STEP/RATE
    ratio = (actual*words).sum()/(targets*words).sum()
    return torch.stack((average((actual-targets).abs(), words)*ms,
                        average((actual-targets).abs(), gaps)*ms,
                        average((counts-mas).abs(), valid)*ms, ratio, actual.sum()/targets.sum()))


def scale_score(reader, fitting):
    # Match recorded utterance time at the same ceiling used by Piper.
    scales = torch.linspace(.85, 1.90, 106, device="cuda")
    errors = torch.zeros_like(scales)
    for pack in fitting:
        hidden, _, _, targets, valid, _, _ = pack
        log_duration = reader.model_g.dp(hidden, valid[:, None].float(), reverse=True, noise_scale=0.)[:, 0]
        prediction = (log_duration.exp()[None]*scales[:, None, None]).ceil()*valid
        ratio = prediction.sum(-1)/targets.sum(-1)
        errors += ratio.log().abs().sum(-1)
    selected = errors.argmin()
    return round(float(scales[selected]), 2)


@torch.no_grad()
def parent_metrics(reader, inner, scale):
    values = []
    for pack in inner:
        hidden, _, _, _, valid, _, _ = pack
        duration = reader.model_g.dp(hidden, valid[:, None].float(), reverse=True, noise_scale=0.)[:, 0]
        values.append(measure((duration.exp()*scale).ceil(), pack))
    return torch.stack(values).mean(0).tolist()


@torch.no_grad()
def evaluate(predictor, inner):
    predictor.eval()
    metrics = []
    for pack in inner:
        hidden, _, _, _, valid, _, _ = pack
        predicted = predictor(hidden, valid[:, None].float())[:, 0].exp().ceil()
        metrics.append(measure(predicted, pack))
    return torch.stack(metrics).mean(0)


@torch.no_grad()
def save(parent, predictor, file, *, stochastic=False):
    with torch.serialization.safe_globals([PosixPath]):
        state = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)
    model = state["state_dict"]
    prefix = "model_g.dp."
    weights = {key: value for key, value in model.items() if not key.startswith(prefix)}
    weights.update({prefix+key: value.cpu() for key,value in predictor.state_dict().items()})
    params = dict(state["hyper_parameters"], use_sdp=stochastic)
    new = dict(state_dict=weights, hyper_parameters=params,
               **{"pytorch-lightning_version": state["pytorch-lightning_version"]})
    temporary = file.with_suffix(".tmp")
    torch.save(new, temporary)
    temporary.replace(file)


def fit(reader, rows, inner, parent, file, arm, seed, updates):
    from piper_tts.train.vits.models import DurationPredictor

    since = time.monotonic()
    torch.manual_seed(seed)
    draws = np.random.default_rng(seed)
    net = DurationPredictor(reader.hparams.hidden_channels, 256, 3, .1).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00035, fused=True)
    curve, best, selected = {}, float("inf"), None
    for step in range(1, updates+1):
        net.train()
        selected_rows = [rows[i] for i in draws.integers(len(rows), size=24)]
        hidden, mas, mapping, targets, valid, words, gaps = batch(selected_rows, "cuda")
        logw = net(hidden, valid[:, None].float())[:, 0]
        token_error = F.smooth_l1_loss(logw, (mas.float()-.5).clamp_min(.5).log(),
                                      beta=.4, reduction="none")
        loss = average(token_error, valid)
        if arm == "word-gaps":
            approx = (logw.exp()+.5).clamp_min(1.)
            blocks = block_sum(approx, mapping, targets, valid)
            feasible = block_sum(torch.ones_like(logw), mapping, targets, valid)
            block_error = F.smooth_l1_loss(blocks.log1p(), targets.maximum(feasible).log1p(),
                                           beta=.3, reduction="none")
            total_error = F.smooth_l1_loss(blocks.sum(-1).log(), targets.sum(-1).log(), beta=.3)
            loss = loss+.65*average(block_error, words)+.25*average(block_error, gaps)+.25*total_error
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step not in (min(100, updates), min(320, updates), updates):
            continue
        values = evaluate(net, inner)
        point = (values[0]+.2*values[1]).item()
        if not np.isfinite(point):
            raise ValueError("Duration fit has a nonfinite validation score")
        if point < best:
            best, selected = point, step
            save(parent, net, file)
        curve[step] = values.tolist()
        print(arm, seed, step, [round(x, 3) for x in curve[step]], flush=True)
    return dict(step=selected, curve=curve, seconds=time.monotonic()-since,
                parameters=sum(p.numel() for p in net.parameters()))


def run(args):
    args.output.mkdir(parents=True)
    start = time.monotonic()
    reader = load_model(args.parent)
    if reader.hparams.hop_length != STEP or not reader.model_g.use_sdp:
        raise ValueError("Expected the parent stochastic 256-sample VITS clock")
    (fitting, validation), reasons = cached_targets(args)
    for fold, group in enumerate((fitting, validation)):
        print("Matched", fold, len(group), "examples from", len({row["track"] for row in group}),
              "chapters,", sum(int(row["support"][1::2].sum()) for row in group), "supported words",
              "exclusions", dict(reasons[fold]), "books", dict(Counter(row["track"]//100 for row in group)),
              flush=True)
        if set(row["track"]//100 for row in group) != {0, 1, 2, 3, 5, 7}:
            raise ValueError("Expected each source book in both matched folds")
    with torch.no_grad():
        scale = scale_score(reader, [batch(fitting[k:k+24], "cuda") for k in range(0, len(fitting), 24)])
        inner = [batch(validation[k:k+24], "cuda") for k in range(0, len(validation), 24)]
        result = dict(parent=digest(args.parent), preparation_seconds=time.monotonic()-start,
                      examples=[len(fitting),len(validation)], global_scale=scale,
                      raw=parent_metrics(reader, inner, 1.), global_fit=parent_metrics(reader, inner, scale),
                      fits={})
    print("Parent and uniform", result["raw"], scale, result["global_fit"], flush=True)
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            result["fits"][name] = fit(reader, fitting, inner, args.parent, args.output/f"{name}.ckpt",
                                       arm, seed, args.steps)
            result["peak_mib"] = torch.cuda.max_memory_allocated()//2**20
            (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("parent", "aligned", "source", "data", "piper_cache", "voice", "output"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--alignment-parent", type=Path,
                     help="Original alignment checkpoint when the reader has a fitted prior mean")
    cli.add_argument("--steps", type=int, default=640)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected a positive update count")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args)
