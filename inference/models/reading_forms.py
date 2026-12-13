# SPDX-License-Identifier: GPL-3.0-only
"""Choose function-word pronunciations from clause text and dictionary phones."""

import torch
from torch import nn

from inference.frontend.text import VOWELS, WORD

FORMS = {
    "the": (("d", "ə"), ("d", "iː")),
    "to": (("t", "ə"), ("t", "ʉː")),
    "and": (("ə", "n"), ("ə", "n", "d"), ("a", "n"), ("a", "n", "d")),
}


def features(words, i, lex, vocab):
    left = lex.get(words[i-1], ()) if i else ()
    right = lex.get(words[i+1], ()) if i+1 < len(words) else ()
    vowel = bool(right and right[0][0] in VOWELS)
    x = [float(vowel), float(i == 0), float(i+1 == len(words)),
         min(i, 8)/8, min(len(words)-i-1, 8)/8, len(left)/10, len(right)/10]
    for phone in (left[-1] if left else None, right[0] if right else None):
        x.extend(float(phone == p) for p in vocab)
    return x


def model(size, classes):
    return nn.Sequential(nn.Linear(size, 32), nn.SiLU(), nn.Linear(32, classes))


class Forms:
    def __init__(self, state):
        from inference.backends.reading_graphs import exported
        self.vocab = state["phones"]
        self.models = {}
        for word, weights in state["weights"].items():
            if exported() and weights:
                self.models[word] = None
                continue
            self.models[word] = []
            for params in weights:
                net = model(7+2*len(self.vocab), len(FORMS[word]))
                net.load_state_dict(params)
                self.models[word].append(net.eval())

    @torch.no_grad()
    def __call__(self, tokens, lex):
        choices = {}
        words = []
        offset = 0
        for token in [*tokens, "."]:
            if WORD.fullmatch(token):
                words.append(token)
                continue
            for i, word in enumerate(words):
                if word not in self.models or lex.get(word) != FORMS[word][0]:
                    continue
                x = features(words, i, lex, self.vocab)
                nets = self.models[word]
                if nets is None or nets:
                    from inference.backends.reading_graphs import Ensemble, run
                    inputs = torch.tensor(x)
                    scores = run("form_"+word, lambda: Ensemble(nets, "softmax"), inputs)
                    index = int(scores.argmax())
                else:
                    index = int(x[0])
                choices[offset+i] = FORMS[word][index]
            offset += len(words)
            words = []
        return choices
