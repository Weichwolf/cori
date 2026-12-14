# SPDX-License-Identifier: GPL-3.0-only
"""Estimate contextual word information from a frozen masked language model."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from inference.backends.reading_graphs import asset
from inference.models.reading_semantics import ROOT, _encoder, encode, pieces

WINDOW = 190
MASK_GROUPS = 5
INFORMATION_WIDTH = 3


@lru_cache(maxsize=1)
def masked_encoder(device, root):
    from safetensors import safe_open

    vocab, prefix = _encoder(device) if root == ROOT else _encoder(device, root)
    names = ("cls.predictions.", *(f"bert.encoder.layer.{i}." for i in range(8, 12)))
    with safe_open(root/"model.safetensors", framework="pt", device=device) as model:
        tail = {name: model.get_tensor(name) for name in model.keys() if name.startswith(names)}
    if "cls.predictions.bias" not in tail or "bert.encoder.layer.11.output.dense.weight" not in tail:
        raise ValueError("Contextual word surprisal requires the full pinned BERT checkpoint")
    return vocab, {**prefix, **tail}


def sentences(parts):
    """Keep the original punctuation tokens and index only spoken words."""
    records = []
    for words, mark, previous in parts:
        if not records or not previous or previous in (".", "!", "?"):
            records.append([])
        records[-1].extend((word, True) for word in words)
        records[-1].extend((symbol, False) for symbol in mark)
    return records


def mask_windows(records, vocab, stride=MASK_GROUPS, width=WINDOW):
    """Mask whole words, leaving nearby words visible in each pass."""
    tokens = []
    starts = []
    for token, spoken in records:
        if spoken:
            ids = pieces(token, vocab)
            starts.append((len(tokens), len(tokens)+len(ids)))
            tokens.extend(ids)
        elif token in vocab:
            tokens.append(vocab[token])
    seen = 0
    while seen < len(starts):
        first, last = starts[seen]
        left = max(0, min(first-(width-(last-first))//2, len(tokens)-width))
        stop = len(starts)
        if left+width < len(tokens):
            stop = seen+1
            while stop < len(starts) and starts[stop][1] <= left+3*width//4:
                stop += 1
        if starts[stop-1][1] > left+width:
            raise ValueError("A WordPiece span exceeds the surprisal context window")
        window = [vocab["[CLS]"], *tokens[left:left+width], vocab["[SEP]"]]
        for phase in range(min(stride, stop-seen)):
            ids = window.copy()
            masked = []
            for word in range(seen+phase, stop, stride):
                a, b = starts[word]
                for col in range(a-left+1, b-left+1):
                    masked.append((word, col, ids[col]))
                    ids[col] = vocab["[MASK]"]
            yield ids, masked
        seen = stop


def token_cost(ids, coords, labels, weights):
    hidden = encode(ids, weights, 12)[coords[:, 0], coords[:, 1]]
    base = "cls.predictions.transform."
    z = F.gelu(F.linear(hidden, weights[base+"dense.weight"], weights[base+"dense.bias"]))
    z = F.layer_norm(z, (768,), weights[base+"LayerNorm.gamma"], weights[base+"LayerNorm.beta"], 1e-12)
    logits = F.linear(z, weights["bert.embeddings.word_embeddings.weight"], weights["cls.predictions.bias"])
    return F.cross_entropy(logits.float(), labels, reduction="none")


@torch.no_grad()
def surprisal(groups, device, *, stride=MASK_GROUPS):
    """Return mean negative log probability per WordPiece for each word."""
    if stride < 1:
        raise ValueError("Mask groups must have positive stride")
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    vocab, weights = masked_encoder(str(target), asset("bert", ROOT))
    jobs, lengths, first = [], [], 0
    for parts in groups:
        count = 0
        for sentence in sentences(parts):
            jobs.extend((ids, [(word+first+count, col, label) for word, col, label in masked])
                        for ids, masked in mask_windows(sentence, vocab, stride=stride))
            count += sum(spoken for _, spoken in sentence)
        lengths.append(count)
        first += count
    if not jobs:
        return [torch.empty(0, device=device) for _ in lengths]
    result = torch.zeros(first, device=device)
    support = torch.zeros_like(result)
    jobs.sort(key=lambda job: len(job[0]))
    for k in range(0, len(jobs), 48):
        subset = jobs[k:k+48]
        width = max(len(ids) for ids, _ in subset)
        tokens = torch.tensor([ids+[0]*(width-len(ids)) for ids, _ in subset], device=device)
        coords, labels, words = zip(*[((i, col), actual, word)
                                      for i, (_, masked) in enumerate(subset) for word, col, actual in masked])
        word_ids = torch.tensor(words, device=device)
        with torch.autocast(target.type, torch.bfloat16, enabled=target.type == "cuda"):
            cost = token_cost(tokens, torch.tensor(coords, device=device),
                              torch.tensor(labels, device=device), weights)
        result.index_add_(0, word_ids, cost)
        support.index_add_(0, word_ids, torch.ones_like(cost))
    if (support == 0).any():
        raise ValueError("Missing language-model estimate for a spoken word")
    return list((result/support).split(lengths))


def information_features(parts, frequency, device, measured=None):
    parts_by_sentence = sentences(parts)
    words = [word for sentence in parts_by_sentence for word, spoken in sentence if spoken]
    lexical = torch.tensor([frequency.get(word, 0) for word in words], device=device, dtype=torch.float32)
    lexical = lexical.log1p()/8
    if measured is None:
        raw = relative = torch.zeros_like(lexical)
    else:
        raw = measured.to(device)/5
        pieces_per_sentence = [sum(spoken for _, spoken in sentence) for sentence in parts_by_sentence]
        relative = torch.cat([row-row.mean() for row in raw.split(pieces_per_sentence)])
    return torch.stack((lexical, raw, relative), dim=-1)
