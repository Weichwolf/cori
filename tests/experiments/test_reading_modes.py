# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import patch

import numpy as np
import torch

from inference.models.reading_modes import alternatives, describe, HINTS, layout, predict, Register, STRUCTURE


class ReadingModesTest(unittest.TestCase):
    def test_verb_substitution(self):
        for text in ('“Stop!” shouted the driver.', '“Stop!” he shouted.'):
            (index, actual, neutral), = alternatives(layout(text))
            self.assertEqual(index, 0)
            self.assertEqual(actual[2:], neutral[2:])
            self.assertEqual(actual[0][:STRUCTURE], neutral[0][:STRUCTURE])
            self.assertEqual(len(actual[0]), HINTS)
            self.assertEqual([w for w in actual[1] if w not in neutral[1]], ["shouted"])
            self.assertIn("said", neutral[1])

    def test_inline(self):
        units = layout('They gave the same “stock” kisses.')
        self.assertTrue(describe(units, 1)[0][STRUCTURE-1])
        self.assertFalse(list(alternatives(units)))

    def test_scope(self):
        for text in ('“Listen,” she said.', '“Hello!”\n\nShe cried.', 'He shouted at me.',
                     '“Stop!” she called the police.', '“Will you come?”'):
            self.assertEqual(predict(text, False, {}), [])

    def test_quiet_context(self):
        (_, actual, neutral), = alternatives(layout('“Leave it,” she whispered.'))
        self.assertTrue(actual[0][-1])
        self.assertFalse(neutral[0][-1])

    def test_identical_vectors_cancel(self):
        with patch('inference.models.reading_modes.encode', return_value=torch.ones(2, HINTS)):
            for centres in (None, torch.ones(6, 4)):
                weights = Register(HINTS, 48, 4 if centres is None else 6).state_dict()
                config = dict(states=[weights], inputs=HINTS, centres=centres)
                (span, change), = predict('“Run!” he yelled.', False, config)
                self.assertEqual(span[:2], (0, 1))
                np.testing.assert_array_equal(change, np.zeros(4))
