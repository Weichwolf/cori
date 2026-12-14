# SPDX-License-Identifier: GPL-3.0-only

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.word_surprisal_trials import attach
from inference.models.control_frames import expand
from inference.models.reading_word_accent import WordAccent
from inference.models.reading_word_surprisal import information_features, mask_windows
from inference.models.reading_word_timing import redistribute


class SurprisalTest(unittest.TestCase):
    def test_long_text_masks_all_pieces_of_every_word_once(self):
        vocab = {name: n for n, name in enumerate(
            ("[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]", "read", "##ing", "a", "."))}
        sentence = [("reading", True), ("a", True), ("reading", True),
                    (".", False), ("reading", True), ("a", True), ("reading", True)]
        seen = {}
        for ids, masked in mask_windows(sentence, vocab, stride=2, width=7):
            self.assertLessEqual(len(ids), 9)
            self.assertEqual(ids[0], vocab["[CLS]"])
            self.assertEqual(ids[-1], vocab["[SEP]"])
            for word, index, label in masked:
                self.assertEqual(ids[index], vocab["[MASK]"])
                self.assertNotEqual(label, vocab["."])
                seen.setdefault(word, []).append(label)
        read = [vocab["read"], vocab["##ing"]]
        self.assertEqual(seen, {0: read, 1: [vocab["a"]], 2: read,
                                3: read, 4: [vocab["a"]], 5: read})

    def test_relative_information_centers_each_sentence(self):
        parts = [(["she", "read"], ".", ""), (["he", "watched"], ".", ".")]
        info = information_features(parts, {"she": 9}, "cpu", torch.tensor([4., 6., 9., 7.]))
        torch.testing.assert_close(info[:, 2], torch.tensor([-.2, .2, .2, -.2]))
        self.assertGreater(info[0, 0].item(), info[1, 0].item())

    def test_adding_features_can_preserve_a_trained_word_head(self):
        base = WordAccent(contour=True).eval()
        extended = WordAccent(contour=True, information=True).eval()
        with torch.no_grad():
            base.head[-1].weight.normal_(0., .03)
            state = base.state_dict()
            state["project.0.weight"] = F.pad(state["project.0.weight"], (0, 3))
            extended.load_state_dict(state)
            x = torch.randn(1, 5, base.project[0].in_features+4)
            x[..., -2:] = 1
            valid = torch.ones(1, 5, dtype=torch.bool)
            torch.testing.assert_close(extended(attach(x, torch.randn(1,5,3)), valid), base(x, valid))

    def test_retiming_preserves_pauses_and_each_clause_budget(self):
        phone = np.zeros((8, 10), dtype=np.float32)
        phone[:, 2] = [1, 2, 3, 4, 1, 5, 6, 1]
        phone[:, 7] = [0, 1, 0, 1, 0, 1, 1, 0]
        frames = expand(phone, np.array([5, 8, 1, 9, 8, 12, 12, 7]))
        pitch = np.linspace(0, 1, len(frames), dtype=np.float32)
        frames = np.column_stack((frames[:, :-2], pitch, frames[:, -2:]))
        parts = [(["a", "word"], ",", ""), (["then", "more"], ".", ",")]
        out = redistribute(frames, parts, np.array([.20, -.20, -.20, .20]), silence=1)
        self.assertEqual(len(out), len(frames))
        np.testing.assert_array_equal(out[out[:, 2] == 1], frames[frames[:, 2] == 1])
        self.assertNotEqual(np.count_nonzero(out[:, 2] == 4), 9)
        self.assertEqual(np.count_nonzero(np.isin(out[:,2], (2, 3, 4))), 18)
        self.assertEqual(np.count_nonzero(np.isin(out[:,2], (5, 6))), 24)
