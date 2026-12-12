# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from breath import cc_tables, scale_controllers
from voice_search import colour, gains, HIGH, LOW, population, START


class VoiceSearchTests(unittest.TestCase):
    def test_controller_identity_and_limits(self):
        with self.assertRaises(ValueError):
            cc_tables(-1,147)
        for table in cc_tables(8,100).values():
            self.assertEqual(table,list(range(128)))
        events = [(0,[176,2,80]),(3,[176,2,120]),(4,[176,53,8]),(5,[144,2,120]),
                  (6,[224,53,8]),(8,[176,53,0])]
        scale_controllers(events,[7,147])
        self.assertEqual([m[-1] for _,m in events],[80,127,7,120,8,0])

    def test_filter_protection(self):
        x = np.array([0,20,*([30800,-22000]*300),20,0],np.int16)
        bands = colour(x,{})
        self.assertTrue(bands.any())
        self.assertFalse(colour(x,dict(loop=(10,20))).any())
        self.assertFalse(colour(x,dict(inhale=True)).any())
        np.testing.assert_array_equal(x+bands@gains(START),x)
        for p in (LOW,HIGH):
            y = x+bands@gains(p)
            self.assertLessEqual(max(abs(y)),32767)
            np.testing.assert_array_equal(y[:10],x[:10])
            np.testing.assert_array_equal(y[-10:],x[-10:])

    def test_search_keeps_incumbent(self):
        def score(p):
            self.assertTrue(np.all((LOW<=p)&(p<=HIGH)))
            self.assertTrue(all(isinstance(x,int) for x in p[4:]))
            return sum((p-LOW)**2)
        history = population(score,5,3,8)
        self.assertEqual(history,population(score,5,3,8))
        self.assertLessEqual(history[-1]["loss"],history[0]["loss"])
