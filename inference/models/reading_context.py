# SPDX-License-Identifier: GPL-3.0-only
"""Predict grammatical roles from surrounding words without seeing the target."""

import torch
from torch import nn

NOUN, MODIFIER, BARE, THIRD, PAST = range(5)
WINDOW = 10


def windows(words, vocab):
    padded = [0]*WINDOW+[vocab.get(w, 1) for w in words]+[0]*WINDOW
    return [padded[i:i+WINDOW]+padded[i+2*WINDOW:i+WINDOW:-1] for i in range(len(words))]


class Roles(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.embed = nn.Embedding(size, width, padding_idx=0)
        self.reader = nn.GRU(width, width, batch_first=True)
        self.output = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(),
                                    nn.Dropout(.2), nn.Linear(width, 5))

    def forward(self, context):
        x = self.embed(context.reshape(-1, WINDOW))
        _, h = self.reader(x)
        return self.output(h[0].reshape(len(context), -1))


# Both alternatives use the existing UK acoustic inventory. The first is
# the default pronunciation. Labels describe grammatical readings.
PAIRS = {
    "read": ("bare", "ɹ iː d", "past", "ɹ ɛ d"),
    "live": ("verb", "l ɪ v", "other", "l aj v"),
    "lives": ("verb", "l ɪ v z", "other", "l aj v z"),
    "use": ("verb", "j ʉː z", "other", "j ʉː s"),
    "close": ("other", "k l əw s", "verb", "k l əw z"),
    "wind": ("other", "w ɪ n d", "verb", "w aj n d"),
    "wound": ("other", "w ʉː n d", "verb", "w aw n d"),
    "object": ("other", "ɒ b dʒ ɛ k t", "verb", "ə b dʒ ɛ k t"),
    "present": ("other", "p ɹ ɛ z ə n t", "verb", "p ɹ ɪ z ɛ n t"),
    "conduct": ("verb", "k ə n d ʌ k t", "other", "k ɒ n d ʌ k t"),
    "separate": ("other", "s ɛ p ə ɹ ə t", "verb", "s ɛ p ə ɹ ej t"),
    "refuse": ("verb", "ɹ ɪ f ʉː z", "other", "ɹ ɛ f j ʉː s"),
    "excuse": ("verb", "ɪ k s k ʉː z", "other", "ɪ k s k ʉː s"),
    "record": ("other", "ɹ ɛ k ɒː d", "verb", "ɹ ɪ k ɒː d"),
    "project": ("other", "p ɹ ɒ dʒ ɛ k t", "verb", "p ɹ ə dʒ ɛ k t"),
    "desert": ("other", "d ɛ z ə t", "verb", "d ɪ z ɜː t"),
    "minute": ("noun", "m ɪ ɲ ɪ t", "modifier", "m aj ɲ ʉː t"),
}
AMBIGUOUS = set(PAIRS)


MODALS = set("can could may might shall should will would must do does did please "
             "don't doesn't didn't won't wouldn't can't cannot couldn't shouldn't".split())
COPULA = set("is am are was were be being been it's that's they're we're".split())


def contracted_read(words, i):
    """Resolve high-confidence had/would contrasts. Leave ambiguous cases to Roles."""
    if not i or words[i-1] not in {"i'd", "you'd", "he'd", "she'd", "we'd", "they'd"}:
        return None
    left = words[:i-1]
    right = words[i+1:i+8]
    if left[-1:] == ["that"]:
        left = left[:-1]
    if left[-1:] in (["check"], ["checked"]) or left[-2:] in (["make", "sure"], ["made", "sure"]):
        return "past"
    if (left[-1:] in (["whether"], ["if"]) and "before" in right
            and (right.index("before")+1 == len(right) or right[right.index("before")+1] in ".,!?")):
        return "past"
    if left[:1] == ["if"] and left[-1:] == [","] and {"had", "were"} & set(left):
        return "bare"
    if "if" in right and {"had", "were"} & set(right[right.index("if")+1:]):
        return "bare"
    return None


def choose(words, i, probs):
    """Apply grammatical constraints before resolving uncertain readings by context."""
    word = words[i]
    before = words[i-1] if i else ""
    after = words[i+1] if i+1 < len(words) else ""
    modal = before in MODALS or before.endswith("'ll")
    if word == "read":
        contracted = contracted_read(words, i)
        if contracted:
            return contracted
        # An intervening adverb may separate the auxiliary from the verb.
        # In particular, dialogue tags can interrupt a polite imperative.
        if before == "just":
            lead = words[i-2] if i >= 2 else ""
            if not lead or (lead == "," and "please" in words[:i-2]):
                return "bare"
            before = lead
            modal = before in MODALS or before.endswith("'ll")
        if before in ("have", "has", "had", "i've", "we've", "they've", "you've",
                      "haven't", "hasn't", "hadn't", "already"):
            return "past"
        if modal or before == "to":
            return "bare"
        if before in ("i", "we", "they", "you") and "every" in words[i+1:i+6]:
            return "bare"
        return "past" if probs[PAST] > probs[BARE] else "bare"
    if word == "minute":
        return "modifier" if probs[MODIFIER] > .55 else "noun"
    if word == "wound":
        # The infinitive of injure shares its vowel with the noun.
        return "verb" if not modal and before != "to" and probs[PAST] > .5 else "other"
    if modal and word != "lives":
        return "verb"
    if word == "live":
        if before in COPULA:
            return "other"
        if before == "to" or after in ("in", "on", "with", "and", "to", "there", "here"):
            return "verb"
        return "other" if probs[MODIFIER] > .5 else "verb"
    if word == "close" and after in ("by", "to", "together", "enough"):
        return "other"
    if word == "present" and (before in COPULA or before in ("ever", "often")):
        return "other"
    return "verb" if sum(probs[BARE:]) > .5 else "other"


class Context(nn.Module):
    targets = AMBIGUOUS

    def __init__(self, state):
        super().__init__()
        self.vocab = state["vocab"]
        self.models = nn.ModuleList()
        from inference.backends.reading_graphs import exported
        if not exported():
            for width, weights in state["models"]:
                model = Roles(len(self.vocab)+2, width)
                model.load_state_dict(weights)
                self.models.append(model)

    @torch.inference_mode()
    def forward(self, tokens):
        from inference.frontend.text import WORD
        selected, inputs = [], []
        offset = start = 0
        for end, mark in enumerate(tokens, 1):
            if mark[0] not in ".!?" and end < len(tokens):
                continue
            words = tokens[start:end]
            start = end
            rows = windows(words, self.vocab)
            for i, w in enumerate(words):
                if w in PAIRS:
                    selected.append((offset, words, i))
                    inputs.append(rows[i])
                offset += int(bool(WORD.fullmatch(w)))
        if not selected:
            return {}
        from inference.backends.reading_graphs import Ensemble, run
        x = torch.tensor(inputs, device=next(self.parameters(), torch.empty(0)).device)
        p = run("roles", lambda: Ensemble(self.models, "softmax"), x)
        result = {}
        for (index, words, i), prob in zip(selected, p.tolist(), strict=True):
            word = words[i]
            role = choose(words, i, prob)
            default, first, _, second = PAIRS[word]
            result[index] = tuple((first if role == default else second).split())
        return result
