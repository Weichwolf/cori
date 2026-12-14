# SPDX-License-Identifier: GPL-3.0-only
"""Predict a shared pitch offset for each uninterrupted stretch of a voice."""

from itertools import groupby

import torch
from torch import nn

from inference.models.reading_dialogue import quoted


def features(rows, base, offset, flags):
    if len(flags) != len(rows):
        raise ValueError("Quotation state differs from the word clock")
    pitch = base[:, 1:3]+offset[:, None]
    voiced = base[:, 3:] >= 2
    lengths = [len(list(group)) for _, group in groupby(flags)]
    result = []
    start = 0
    for n in lengths:
        region = slice(start, start+n)
        valid = voiced[region]
        mean = (pitch[region]*valid).sum()/valid.sum().clamp_min(1)
        role = rows.new_tensor([flags[start], start == 0, start+n == len(rows), n/10,
                                len(rows)/20, sum(flags)/len(rows)])
        result.append(torch.cat((role, mean[None], rows[region].mean(0))))
        start += n
    return torch.stack(result), lengths


CUES = (
    {"she"}, {"he"}, {"mother", "girl", "woman", "lady", "wife", "mrs", "miss", "daughter"},
    {"father", "boy", "man", "gentleman", "husband", "mr", "son"},
    {"said", "replied", "answered", "continued", "added"}, {"asked", "inquired"},
    {"whispered", "murmured", "softly", "quietly"}, {"cried", "shouted", "called", "exclaimed"},
)


def attribution(parts, lengths, words, starts_quoted):
    """Share reporting words with adjoining speech, excluding other quotations."""
    if sum(lengths) != len(words):
        raise ValueError("Unexpected attribution word count")
    turns = []
    start = 0
    for length in lengths:
        turns.append(set(words[start:start+length]))
        start += length
    cues, context = [], []
    for i in range(len(turns)):
        speech = bool(starts_quoted) != bool(i % 2)
        adjacent = [j for j in (i-1, i+1) if 0 <= j < len(turns)] if speech else [i]
        reporting = set().union(*(turns[j] for j in adjacent))
        hits = [int(bool(group & reporting)) for group in CUES]
        cues.append(hits+[v*speech for v in hits])
        context.append(parts[adjacent, 7:].mean(0))
    return torch.cat((parts[:, :7], parts.new_tensor(cues), torch.stack(context)), 1)


def network(size, width):
    net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25), nn.Linear(width, 1), nn.Tanh())
    nn.init.zeros_(net[-2].weight)
    nn.init.zeros_(net[-2].bias)
    return net


def adjust(rows, base, offsets, lengths, text, inside, config):
    flags, _ = quoted(text, inside)
    if len(flags) != len(rows) or sum(lengths) != len(rows):
        raise ValueError("Unexpected turn length")
    if config.get("attribution"):
        from inference.frontend.clauses import clauses
        tokens = [word for words, _ in clauses(text, complete=True) for word in words]
    result = offsets.clone()
    start = 0
    net = network(config["size"], config["width"]).to(rows.device).eval()
    for length in lengths:
        section = slice(start, start+length)
        q = flags[section]
        if any(q) and not all(q):
            x, sizes = features(rows[section], base[section], offsets[section], q)
            if config.get("attribution"):
                x = attribution(x, sizes, tokens[section], q[0])
            values = []
            for weights in config["states"]:
                net.load_state_dict(weights)
                values.append(net(x[:, :config["size"]]).flatten())
            shift = .8*torch.stack(values).mean(0)
            result[section] += torch.repeat_interleave(shift, shift.new_tensor(sizes, dtype=torch.long),
                                                      output_size=length)
        start += length
    return result
