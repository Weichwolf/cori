# SPDX-License-Identifier: GPL-3.0-only

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.archive.lateral import encode, labels, mismatch
from experiments.archive.onset_pairs import collect
from experiments.archive.lateral_cover import compatible, pair
from experiments.archive.speech import choose_phrase


class LateralTests(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(encode({0:["l","ɫ"],1:["ɫ","a","ɫ"],2:["ʎ","a"]}),{"0":2,"1":5})
        u = dict(phones=["a","l","i"],laterals=[(1,True)])
        self.assertEqual(mismatch(u,u["phones"],0,set()),1.)
        self.assertEqual(mismatch(u,u["phones"],0,{1}),0.)
        u = dict(phones=["a","l"],laterals=[(1,True)])
        self.assertEqual(mismatch(u,["a","l","ɪ"],0,set()),.5)
        self.assertEqual(mismatch(u,["a","l","t"],0,set()),0.)

    def test_same_word_and_boundary(self):
        def unit(key,pair,items):
            return dict(phones=list(pair),laterals=items,key=key,velocity=100,
                        start=0,stop=3000,pitch_start=210,pitch_end=210,
                        level_start=-28,level_end=-28,track=1,source_start=1,source_stop=3001)
        dark = unit(11,"la",[(0,True)])
        clear = unit(12,"la",[(0,False)])
        inventory = {("l","a"):[dark,clear]}
        def select(words,cost):
            return choose_phrase(["l","a"],inventory,[210]*2,[3000]*2,words,lateral_cost=cost)[0][0]
        self.assertIs(select([(0,1,"la")],4),clear)
        self.assertIs(select([(0,0,"all"),(1,1,"and")],4),dark)
        self.assertIs(select([(0,1,"la")],0),dark)
        with self.assertRaises(ValueError):
            select([],-1)

    def test_inventory(self):
        def tier(path,name):
            if name=="words":
                return [(0,.08,"all"),(.08,.16,"and"),(.16,.32,"last")]
            return [(0,.08,"ɫ"),(.08,.16,"a"),(.16,.24,"l"),(.24,.32,"a")]
        unit = dict(file="one",track=1,phones=["l","a"],source_start=1764,source_stop=5292)
        row = dict(role="inventory",track=1,offset_seconds=0,duration=.32,id="01-0001",anchor_coverage=1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"clips.json").write_text(json.dumps([row]))
            with patch('experiments.archive.lateral.read_tier',tier),patch('experiments.archive.onset_pairs.read_tier',tier):
                self.assertEqual(labels(root,[unit]),{0:["ɫ","a"]})
                wanted,pool = collect(root,[unit],True)
                self.assertEqual(wanted,{"one":("l","a")})
                self.assertEqual(len(pool["l","a"]),1)
                self.assertEqual(pool["l","a"][0].start,8820)
            (root/"clips.json").write_text(json.dumps([dict(row,track=6)]))
            with self.assertRaises(ValueError):
                labels(root,[unit])
            with self.assertRaises(ValueError):
                collect(root,[unit],True)

    def test_coverage(self):
        self.assertEqual(pair(("ɫ","a")),(("l","a"),True))
        self.assertEqual(pair(("ə","ʎ")),(("ə","l"),False))
        self.assertIsNone(pair(("t","a")))
        self.assertIsNone(pair(("l","s")))
        units = [dict(key=1,phones=["a","l"]),dict(key=1,phones=["x","l"])]
        self.assertFalse(compatible(units,0,("l","a")))
        self.assertFalse(compatible(units,0,("ə","x")))
        self.assertTrue(compatible(units,0,("ə","l")))
        units[1]["key"] = 2
        self.assertTrue(compatible(units,0,("l","a")))
