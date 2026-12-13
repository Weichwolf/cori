# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.archive.dental import targets_for, penalty, release_positions
from experiments.archive.dental_cover import identity, choices
from experiments.archive.lateral import encode
from experiments.archive.speech import choose_phrase


class DentalTests(unittest.TestCase):
    def test_spelling(self):
        for word,phones,expected in [
                ("they","de",{0}),("other","ʌdə",{1}),("ladder","ladə",set()),
                ("death","dɛθ",set()),("thousand","θazənd",set()),
                ("breathed","bɹiðd",set()),("that","ðat",set()),
                ("thread","dɹɛd",{0}),("their","dɛ",{0})]:
            with self.subTest(word=word):
                self.assertEqual(targets_for(phones,[(0,len(phones)-1,word)]),expected)

    def test_masks(self):
        self.assertEqual(encode({0:["dʲ","d̪"],1:["d"]},"d̪"),{"0":2})
        self.assertEqual(identity(["dʲ","d̪"]),(("d","d"),(False,True)))
        self.assertIsNone(identity(["a","s"]))
        u = dict(phones=["a","d","ə"],dentals=[(1,True)])
        self.assertEqual(penalty(u,set(),2,{3},1.5),2.5)
        self.assertEqual(penalty(u,{3},2,{3},1.5),0.)
        u = dict(phones=["a","d"],dentals=[(1,True)])
        self.assertEqual(penalty(u,set(),2,{3},1.5),.5)
        self.assertEqual(release_positions("adə",[(0,1,"add"),(2,2,"a")]),set())
        self.assertEqual(release_positions("adə",[(0,2,"adder")]),{1})

    def test_selector(self):
        def unit(key,dental):
            return dict(phones=["d","ə"],dentals=[(0,dental)],key=key,velocity=100,
                        start=0,stop=3000,pitch_start=210,pitch_end=210,
                        level_start=-28,level_end=-28,track=1,source_start=1,source_stop=3001)
        inventory = {("d","ə"):[unit(11,True),unit(12,False)]}
        def select(word,cost):
            return choose_phrase(["d","ə"],inventory,[210]*2,[3000]*2,
                                 [(0,1,word)],dental_cost=cost)[0][0]["key"]
        self.assertEqual(select("the",8),11)
        self.assertEqual(select("duh",8),12)
        self.assertEqual(select("duh",0),11)
        with self.assertRaises(ValueError):
            select("the",float("nan"))

    def test_combined_duration_and_dental_costs(self):
        edges = {}
        for i,pair in enumerate(("#d","də","ə#")):
            edges[tuple(pair)] = [dict(phones=list(pair),key=i,velocity=100,
                    start=0,stop=3000,pitch_start=210,pitch_end=210,
                    dentals=[(pair.index("d"),True)] if "d" in pair else [])]
        with patch('experiments.archive.speech.cost',return_value=0.):
            path = choose_phrase("#də#",edges,[210]*4,[3000]*4,[(1,2,"the")],
                                 dental_cost=8.,span_weight=1.)
        self.assertEqual(len(path),3)

    def test_missing_transitions(self):
        row = dict(track=1,id="source",offset_seconds=0,anchor_coverage=1.)
        def tier(path,name):
            if name=="words":
                return [(0,.3,"udder")]
            return [(0,.1,"ʌ"),(.1,.2,"d"),(.2,.3,"ə")]
        with patch('experiments.archive.dental_cover.read_tier',tier):
            pool = choices(Path("."),[row],{0:["ʌ","d"],1:["d̪","ə"]},True)
        self.assertEqual(set(pool),{identity(["d","ə"]),identity(["ʌ","d","ə"])})
