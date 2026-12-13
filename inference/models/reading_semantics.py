# SPDX-License-Identifier: GPL-3.0-only
"""Frozen English BERT features for word boundaries inside normalized clauses."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from inference.backends.reading_graphs import asset, ensemble, run

ROOT = Path(__file__).resolve().parents[2]/"local/cori-speech/bert"
HASHES = {
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3",
}


def pieces(word, vocab):
    """Greedy WordPiece on one lower-case ASCII word, splitting apostrophes."""
    if len(word) > 100:
        return [vocab["[UNK]"]]
    ids = []
    for token in word.replace("'", " ' ").split():
        start = 0
        while start < len(token):
            for end in range(len(token), start, -1):
                key = ("##" if start else "")+token[start:end]
                if key in vocab:
                    ids.append(vocab[key])
                    start = end
                    break
            else:
                return [vocab["[UNK]"]]
    return ids


def encoder(device):
    """Share weights across explicit and implicit names of the current GPU."""
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    root = asset("bert", ROOT)
    return _encoder(str(target)) if root == ROOT else _encoder(str(target), root)


@lru_cache(maxsize=1)
def _encoder(device, root=ROOT):
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise ValueError("Install safetensors for the BERT reader. See experiments/reports/neural-semantics.md") from error
    local_hashes = root/"checksums.json"
    hashes = (json.loads(local_hashes.read_text()) if root != ROOT and local_hashes.is_file() else HASHES)
    if hashes.keys() != HASHES.keys():
        raise ValueError("Expected checksums for the tokenizer and text encoder")
    for filename, digest in hashes.items():
        with (root/filename).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected BERT file {filename}")
    vocab = vocabulary(root/"vocab.txt")
    prefixes = ("bert.embeddings.", *(f"bert.encoder.layer.{i}." for i in range(8)))
    with safe_open(root/"model.safetensors", framework="pt", device=device) as source:
        weights = {k: source.get_tensor(k) for k in source.keys() if k.startswith(prefixes)}
    return vocab, weights


@lru_cache(maxsize=2)
def vocabulary(path):
    return {w: i for i, w in enumerate(path.read_text().splitlines())}


class TextEncoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, ids):
        return encode(ids.long(), self.weights, 8)


def encode(ids, weights, depth):
    """Run the prefix of BERT base needed by a frozen feature probe."""
    def norm(x, prefix):
        name = prefix+"LayerNorm."
        return F.layer_norm(x, (768,), weights[name+"gamma"], weights[name+"beta"], 1e-12)

    def linear(x, prefix):
        return F.linear(x, weights[prefix+".weight"], weights[prefix+".bias"])

    base = "bert.embeddings."
    x = weights[base+"word_embeddings.weight"][ids]
    x = x+weights[base+"token_type_embeddings.weight"][0]
    x = norm(x+weights[base+"position_embeddings.weight"][:ids.size(1)], base)
    active = (ids != 0)[:, None, None, :]
    for i in range(depth):
        prefix = f"bert.encoder.layer.{i}."
        att = prefix+"attention."
        q, k, v = (linear(x, att+"self."+key).unflatten(-1, (12, 64)).transpose(1, 2)
                   for key in ("query", "key", "value"))
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=active)
        z = linear(value.transpose(1, 2).flatten(-2), att+"output.dense")
        h = norm(x+z, att+"output.")
        z = linear(F.gelu(linear(h, prefix+"intermediate.dense")), prefix+"output.dense")
        x = norm(h+z, prefix+"output.")
    return x


def windows(words, mark, vocab, *, all_words=False):
    """Assign each boundary to one context window with both adjacent pieces."""
    tokens, cuts = [], []
    for i, word in enumerate(words):
        if all_words or 2 <= i <= len(words)-2:
            cuts.append(len(tokens))
        tokens.extend(pieces(word, vocab))
    if mark:
        tokens.append(vocab[mark])
    first = 0
    while first < len(cuts):
        start = max(0, min(cuts[first]-128, len(tokens)-510))
        end = first+1
        while end < len(cuts) and (len(tokens)-start <= 510 or cuts[end]-start < 382):
            end += 1
        ids = [vocab["[CLS]"], *tokens[start:start+510], vocab["[SEP]"]]
        yield ids, [1+cut-start for cut in cuts[first:end]]
        first = end


@torch.no_grad()
def vectors(clauses, device, *, all_words=False):
    vocab = vocabulary(asset("bert/vocab.txt", ROOT/"vocab.txt"))
    tokens, positions = [], []
    for words, mark in clauses:
        for ids, cuts in windows(words, mark, vocab, all_words=all_words):
            positions.extend((len(tokens), cut) for cut in cuts)
            tokens.append(ids)
    width = max(map(len, tokens))
    ids = torch.tensor([t+[0]*(width-len(t)) for t in tokens], device=device)
    x = embeddings(ids)
    row, col = torch.tensor(positions, device=device).T
    if all_words:
        return x[row, col]
    return torch.cat((x[row, col-1], x[row, col]), -1)


def embeddings(ids):
    return run("text_encoder", lambda: TextEncoder(encoder(ids.device)[1]), ids)


def score(rows, bundle):
    from inference.models.reading_breaks import describe
    x = torch.tensor([describe(words, i, mark, previous)
                      for _, words, mark, previous in rows
                      for i in range(2, len(words)-1)], dtype=torch.float32)
    if bundle["semantic"]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        features = vectors([(words, mark) for _, words, mark, _ in rows], device)
        x = torch.cat([x, .25*features.cpu()], 1)
    return estimate(x, [len(words)-3 for _, words, _, _ in rows], bundle)


def estimate(x, lengths, bundle):
    from inference.models.reading_boundaries import LEVELS, network
    if "depth" in bundle:
        from inference.models.reading_breaths import probabilities
        p = probabilities(x, lengths, bundle)
        if "prior" in bundle:
            p = torch.lerp(p, estimate(x, lengths, bundle["prior"]), .5)
        return p
    class Prior(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = network(x.size(1), len(LEVELS)+(2 if bundle["joint"] else 0))

        def load_state_dict(self, weights):
            return self.model.load_state_dict(weights)

        def forward(self, values):
            return self.model(values)[:, :len(LEVELS)].sigmoid()

    return ensemble("boundary_prior", Prior, bundle["states"], x)
