# SPDX-License-Identifier: GPL-3.0-only
"""Use the context around printed punctuation to estimate the duration of pauses."""

import torch
from torch import nn

from inference.models.reading_gaps import BINS, boundaries, clauses, median


def sentence_pair(parts, j):
    """Keep intervening punctuation, stopping at sentence edges on either side."""
    start, end = j, j+1
    while start and parts[start-1][1] not in (".", "!", "?"):
        start -= 1
    while end+1 < len(parts) and parts[end][1] not in (".", "!", "?"):
        end += 1

    def join(a, b):
        tokens = []
        for words, mark in parts[a:b]:
            tokens.extend(words)
            tokens.append(mark)
        return tokens+parts[b][0], parts[b][1]

    return join(start, j), join(j+1, end)


def window(pair, vocab):
    """Keep the separator and its neighbors even on unusually long input."""
    from inference.models.reading_semantics import pieces
    (left, mark), (right, end) = pair
    a = [i for word in left for i in pieces(word, vocab)]
    b = [i for word in right for i in pieces(word, vocab)]
    if end:
        b.append(vocab[end])
    start = max(0, min(len(a)-254, len(a)+len(b)-509))
    tokens = (a+[vocab[mark]]+b)[start:start+510]
    return [vocab["[CLS]"], *tokens, vocab["[SEP]"]], len(a)-start+1


@torch.no_grad()
def encode_pairs(pairs, device):
    from inference.backends.reading_graphs import asset
    from inference.models.reading_semantics import ROOT, embeddings, vocabulary
    vocab = vocabulary(asset("bert/vocab.txt", ROOT/"vocab.txt"))
    rows, columns = zip(*(window(pair, vocab) for pair in pairs))
    width = max(map(len, rows))
    ids = torch.tensor([r+[0]*(width-len(r)) for r in rows], device=device)
    h = embeddings(ids)
    i = torch.arange(len(rows), device=device)
    j = torch.tensor(columns, device=device)
    return torch.cat([h[i, j], h[i, j-1], h[i, j+1]], 1)


def features(raw, pairs, device):
    chunks = [encode_pairs(pairs[i:i+96], device) for i in range(0, len(pairs), 96)]
    return torch.cat([torch.tensor(raw, device=device, dtype=torch.float32),
                      .25*torch.cat(chunks)], 1)


def network(size, width):
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.3),
                         nn.Linear(width, BINS))


@torch.inference_mode()
def durations(text, config, marks, *, inside=False):
    parts = list(clauses(text, complete=True))
    rows = list(boundaries(text))
    if not any(mark in marks for _, mark, _ in rows):
        return [None]*len(rows)
    pairs = ([sentence_pair(parts, j) for j in range(len(rows))] if config.get("sentence")
             else list(zip(parts, parts[1:])))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = features([r[2] for r in rows], pairs, device)[:, :config["size"]].cpu()
    from inference.backends.reading_graphs import ensemble
    prob = ensemble("punctuation", lambda: network(config["size"], config["width"]),
                    config["states"], x, activation="softmax")
    if "opening" in config:
        from inference.models.reading_opening_pauses import adjust
        prediction = adjust(text, parts, rows, x, prob, config["opening"], inside)
    else:
        prediction = median(prob)
    if "prior" in config:
        from inference.models.reading_gaps import network as baseline
        prior = baseline(len(rows[0][2]))
        prior.load_state_dict(config["prior"])
        old = median(prior.eval()(x[:, :len(rows[0][2])]).softmax(-1))
        prediction = torch.lerp(old, prediction, .5)
    ms = prediction.tolist()
    return [v if mark in marks else None for v, (_, mark, _) in zip(ms, rows, strict=True)]
