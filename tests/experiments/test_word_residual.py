# SPDX-License-Identifier: GPL-3.0-only

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from experiments.archive.bank import RATE
from experiments.archive.stretch_bank import stretch
from experiments.archive.syllable_time import recover
from experiments.archive.word_budget import groups_for
from experiments.archive.word_residual import contributions, fit


class WordResidualTests(unittest.TestCase):
    def test_shared_recording(self):
        events = [dict(file="a",at=0,centre=0,stop=200,word_cuts=[(50,0)]),
                  dict(file="hold",at=180,centre=20,stop=100,loop=[30,40]),
                  dict(file="b",at=265,centre=15,stop=215,word_cuts=[(55,300)]),
                  dict(file="c",at=480,centre=0,stop=175,word_cuts=[(100,200)])]
        self.assertEqual(list(contributions(events)),[
            (270,300,[("a",150),("b",40)]),(260,200,[("b",160),("c",100)])])

    def test_robust_fit(self):
        x = csr_matrix(np.tile([[100.,0.],[0.,100.]],(100,1)))
        y = np.tile([15.,-8.],100)
        y[0] = -2000
        a,b = fit(x,y)
        self.assertTrue(.11<a<.15)
        self.assertTrue(-.08<b<-.05)

    def test_edit_preserves_edges(self):
        pcm = np.rint(np.sin(np.arange(8820)*2*np.pi/210)*5000).astype("<i2")
        unit = dict(phones=["a","a","a"],start=210,stop=8610,frames=len(pcm),anchors=[4200])
        for gain in (.1,-.1):
            u,x = stretch(unit,pcm,gain)
            self.assertGreater((len(x)-len(pcm))*gain,0)
            self.assertEqual(len(x)-u["stop"],len(pcm)-unit["stop"])
            self.assertLess(abs(2*u["anchors"][0]-(u["stop"]-u["start"])),3)
            np.testing.assert_array_equal(x[:210],pcm[:210])
            np.testing.assert_array_equal(x[-210:],pcm[-210:])
        self.assertIs(stretch(dict(unit,loop=[100,200]),pcm,.1)[1],pcm)

    def test_stressed_hold(self):
        held = dict(phones=["ɪ","ɪ"],start=0,stop=3500,frames=3500,loop=[300,650],nucleus=True)
        phones = ["#","ɪ","b","ə","#"]
        seq = [(dict(phones=phones[i:i+2],start=0,stop=2000,frames=2100,
                     pitch_start=210,pitch_end=210),False) for i in range(4)]
        expr = SimpleNamespace(stress={("test",2):0},nuclei={"ɪ":[held]},
                               insertion_cost=lambda *args:1,sustain_penalty=lambda *args:0)
        words = [(1,3,"test")]
        result = recover(expr,seq,phones,words,[4000]*5,[210]*5,.9)
        self.assertEqual(len(result),5)
        self.assertIn("loop",result[1][0])
        self.assertLessEqual(result[1][0]["stop"],.115*RATE)
        self.assertEqual(recover(expr,seq,phones,words,[2000]*5,[210]*5,.9),seq)
        with self.assertRaises(ValueError):
            recover(expr,seq,phones,words,[2000]*5,[210]*5,1.2)

    def test_fixed_reference_groups(self):
        rows = {0:[100,110,120,90],1:[200,200,140,150]}
        report = groups_for(rows,{0:1,1:2})
        self.assertEqual(report["all_words"]["mae_ms"],[5,40,30])
        self.assertEqual(report["multiple"]["bias_ms"],[0,-60,-50])
        self.assertEqual(report["multiple"]["ratio"],.75)
        self.assertEqual(groups_for(rows,{0:1,1:1})["multiple"]["words"],0)

    def test_no_hold_at_unsafe_join(self):
        phones = ["#","a","b","ə","#"]
        seq = [(dict(phones=phones[i:i+2],start=0,stop=2000,frames=2100,
                     pitch_start=210,pitch_end=210),False) for i in range(4)]
        held = dict(loop=[30,60],start=0,stop=100,frames=100)
        expr = SimpleNamespace(stress={},nuclei={"a":[held]},insertion_cost=lambda *args:50)
        self.assertEqual(recover(expr,seq,phones,[(1,3,"test")],[4000]*5,[210]*5,.9),seq)
