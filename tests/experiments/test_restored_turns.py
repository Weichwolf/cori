# SPDX-License-Identifier: GPL-3.0-only

import unittest

from experiments.neural.quote_continuity import connections
from experiments.neural.restored_turns import folds


class RestoredTurnsTest(unittest.TestCase):
    def test_shared_checks_and_only_inventory_supplement(self):
        six, seven, dev, check = folds([(n,) for n in (1, 2, 3, 501, 802, 806)])
        self.assertEqual(six, [(1,), (501,)])
        self.assertEqual(seven, six+[(806,)])
        self.assertEqual(dev, [(3,)])
        self.assertEqual(check, [(2,), (802,)])

    def test_continuation_and_reset(self):
        units = [(0, 80, 0, 4, ["go", "now"], "."), (80, 160, 4, 8, ["come", "back"], ".")]
        for text, kind in (('“Go now. Come back.”', "continuous"),
                           ('"Go now."\n\n"Come back."', "paragraph"),
                           ('“Go now.” “Come back.”', "reopened")):
            self.assertEqual(list(connections(text, units)), [(kind, (0, 80), (80, 160))])
        self.assertFalse(list(connections('"Go now." Come back.', units)))
        units[1] = (81, *units[1][1:])
        self.assertFalse(list(connections('"Go now. Come back."', units)))
