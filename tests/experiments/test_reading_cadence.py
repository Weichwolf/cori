# SPDX-License-Identifier: GPL-3.0-only
"""Check the two clocks used for word pitch and waveform gain."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class CadenceTests(unittest.TestCase):
    def test_internal_only(self):
        from inference.models.reading_cadence import features
        x = features("Take your time. Go.", [0, 10, 11, 120])
        self.assertEqual(x[:, -2:].tolist(), [[0, 0], [0, 0], [0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            features("Go home.", [0])

    def test_ending(self):
        from inference.models.control_frames import expand
        from inference.models.reading_cadence import Cadence, adjust, gain, STEP
        net = Cadence(8)
        net.layers[-1].bias.data.fill_(.5)
        config = dict(width=8, states=[net.state_dict()], scale=[0, 0, 1, 1], ending=True, silence=1)
        phones = np.zeros((6, 8), dtype=np.float32)
        phones[:, 2] = [1, 2, 3, 1, 4, 1]
        phones[[1, 4], 7] = 1
        counts = np.array([12, 8, 8, 22, 16, 14])
        updated, pitch = adjust("Wait, please.", phones, counts, 1, config)
        db = gain("Wait, please.", expand(phones, updated), config)
        np.testing.assert_array_equal(updated, counts)
        self.assertEqual(len(db), STEP*len(pitch))
        self.assertGreater(pitch[25], pitch[14])
        self.assertTrue((db[12*STEP:28*STEP] > 0).all())
        self.assertFalse(db[28*STEP:].any())
        self.assertFalse(pitch[50:].any())

    def test_no_internal_pause(self):
        from inference.models.reading_cadence import Cadence, predict
        net = Cadence(8)
        net.layers[-1].bias.data.fill_(1.)
        config = dict(width=8, states=[net.state_dict()], scale=[1]*4)
        self.assertFalse(predict("My hat.", [0, 90], config).any())

    def test_dictionary_normalization(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from inference.cli import pronounce, read_lexicon
        with TemporaryDirectory() as folder:
            path = Path(folder)/"lexicon"
            path.write_text("railway 0.99 0.26 1.18 0.95 ɹ ej ɫ w iː\n")
            lexicon = read_lexicon(path)
        vocab = {"#": 1, "ɹ": 2, "ej": 3, "l": 4, "w": 5, "iː": 6}
        x, _ = pronounce("Railway", lexicon, vocab, clauses=True)
        self.assertEqual(x[:, 2].tolist(), [1, 2, 3, 4, 5, 3, 1])
