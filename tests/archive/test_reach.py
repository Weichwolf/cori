# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import patch

import numpy as np

from experiments.archive.expressive_midi import pitch_instability, pitch_limits
from experiments.archive.measure_reach import paired
from experiments.archive.speech import choose_phrase, unreachable


class Reach(unittest.TestCase):
    def test_instability(self):
        pitches = np.array([150.,300.])
        self.assertEqual(pitch_instability(np.array([0,350]),pitches),1)
        self.assertEqual(pitch_instability(np.array([0,1100]),pitches),0)
        self.assertEqual(pitch_instability(np.array([0,350]),np.array([214.,230.])),0)
        self.assertEqual(pitch_instability(np.array([]),np.array([])),0)

    def test_margin(self):
        unit = dict(start=100,stop=4500,phones=["i","n"])
        times = np.array([100,2100,4400])
        records = pitch_limits(unit,times,np.full(3,214.),3)
        self.assertEqual(records,[(0,-45,45),(0,-225,225),(1,-45,45)])
        unit["pitch_limits"] = records
        self.assertAlmostEqual(unreachable(unit,[145,None],0,1),.08)
        self.assertAlmostEqual(unreachable(unit,[0,-145],0,1),.08)

    def test_upward_only(self):
        unit = dict(pitch_limits=[(0,-100,100)],reach_up=True)
        self.assertEqual(unreachable(unit,[-300],0,0),0.)
        self.assertAlmostEqual(unreachable(unit,[300],0,0),.16)

    def test_join_tradeoff(self):
        edges = {tuple(p):[dict(phones=list(p),key=i,velocity=1,start=0,stop=3000,
                                instability_cost=4. if len(p)==3 else 0.,
                                pitch_start=0,pitch_end=0,level_start=-30,level_end=-30,
                                track=i,source_start=0,source_stop=3000)]
                 for i,p in enumerate(["st","ts","sts"])}
        def count(cost):
            return len(choose_phrase("sts",edges,[214]*3,[3000]*3,extra_join_cost=cost))
        self.assertEqual(count(0),2)
        self.assertEqual(count(5),1)

    def test_competing_registers(self):
        takes = [dict(phones=["a","b"],key=i,velocity=1,start=0,stop=3000,
                      pitch_start=214,pitch_end=214,pitch_limits=[(0,c-45,c+45)])
                 for i,c in enumerate([-200,200])]
        def select(c):
            return choose_phrase("ab",{("a","b"):takes},[214]*2,[3000]*2,
                                 register=([c,c],1.))[0][0]["key"]
        self.assertEqual(select(-200),0)
        self.assertEqual(select(200),1)

    def test_independent_clocks(self):
        edges = {tuple(p):[dict(phones=list(p),key=i,velocity=1,start=0,stop=3000)]
                 for i,p in enumerate(["#a","ab","b#"])}
        with patch('experiments.archive.speech.cost',return_value=0.):
            path = choose_phrase("#ab#",edges,[214]*4,[3000]*4,[(1,2,"ab")],
                                 span_weight=1.,register=([None,0.,0.,None],1.))
        self.assertEqual(len(path),3)
        with self.assertRaises(ValueError):
            choose_phrase("ab",edges,[214]*2,[3000]*2,extra_join_cost=-1.)

    def test_common_reference(self):
        a = dict(word="one",original_pitch_hz="110",generated_pitch_hz="110")
        b = dict(a,original_pitch_hz="220",generated_pitch_hz="220")
        key = ("a",0)
        result = paired([{key:a},{key:b}])
        np.testing.assert_allclose(result[0][2],[0,1200])
        with self.assertRaises(ValueError):
            paired([{key:a},{key:dict(b,word="two")}])
