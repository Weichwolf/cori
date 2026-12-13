# SPDX-License-Identifier: GPL-3.0-only
"""Repeated starts, releases and the phone clock."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class Parallel(unittest.TestCase):
    def test_series(self):
        from inference.models.reading_parallel import openings
        self.assertEqual(list(openings('I saw it, I saw him, and I saw her.')),
                         [(3, 0, 2, 2, 1), (6, 1, 2, 2, 2)])

    def test_resets(self):
        from inference.models.reading_parallel import openings
        for sep in [". ", "? ", "! ", ",\n\n"]:
            self.assertEqual(list(openings("You left"+sep+"you came home.")), [])

    def test_intervening_words(self):
        from inference.models.reading_parallel import cues
        rows = list(cues('“We tried,” he said, “we tried again.”'))
        self.assertEqual(len(rows), 1)
        i, x = rows[0]
        self.assertEqual(i, 4)
        self.assertEqual(x[:3], [0, .5, False])

    def test_independent_controls(self):
        import numpy as np
        import torch
        from inference.models.reading_parallel import adjust, model
        phones = np.zeros((4, 8))
        phones[[0, 2, 3], 7] = 1
        phones[1, 2] = 1
        net = model(7, 2)
        with torch.no_grad():
            net[-2].bias.copy_(torch.tensor([-1., -.2, .4, .2]))
        config = dict(size=7, width=2, states=[net.state_dict()])
        counts = np.array([10, 4, 10, 10])
        shift = adjust("Go, go now.", phones, counts, 1, dict(config, pitch=True, pause=False))
        self.assertEqual(len(shift), 34)
        self.assertLess(shift[5], 0)
        self.assertGreater(shift[18], 0)
        self.assertEqual(shift[31], 0)
        self.assertIsNone(adjust("Go, go now.", phones, counts, 1, dict(config, pitch=False, pause=True)))
        self.assertEqual(counts.tolist(), [10, 0, 10, 10])
