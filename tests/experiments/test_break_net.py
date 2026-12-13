# SPDX-License-Identifier: GPL-3.0-only
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.archive.book_cases import audit_bank
from experiments.archive.break_net import compact, cut, inputs, probabilities, train
from experiments.archive.breath_choice import pace
from experiments.archive.breath_group import locate
from experiments.archive.measure_phrasing import positions
from experiments.archive.phrase_net import pack
from experiments.archive.reading_rate import scale


def parse(words):
    return (("PRON",1,"nsubj"),("VERB",-1,"root"),("ADP",3,"case"),("NOUN",1,"obl"))


class PauseTests(unittest.TestCase):
    def test_probability_and_cut(self):
        words = "we left before dawn".split()
        x = inputs(words,parse)
        self.assertEqual(x.shape,(1,154))
        self.assertEqual(inputs(words,parse,2)[0,-3:].tolist(),[0.,1.,0.])
        layers = pack([np.zeros((154,1)),np.zeros(1),np.zeros((1,1)),np.array([0.])])
        np.testing.assert_allclose(probabilities(x,layers),[.5])
        compressed = compact(layers)
        self.assertTrue(compressed[0][2].startswith(":"))
        np.testing.assert_array_equal(probabilities(x,layers),probabilities(x,compressed))
        model = dict(layers=compressed,threshold=.6)
        self.assertIsNone(cut(words,parse,model))
        self.assertIsNone(cut(words[:3],parse,model))
        model["threshold"] = .5
        text,indices = locate("We left before dawn.",parse,model)
        self.assertEqual((text,indices),("we left, before dawn.",{2}))
        with self.assertRaises(ValueError):
            cut(words,parse,dict(model,threshold=0.))
        ranges = [(i,i,w) for i,w in enumerate(words,1)]
        lengths = [3000]*6
        updated = pace(words,ranges,lengths,parse,dict(model,focus=.75))
        self.assertEqual(updated[0],3000)
        self.assertEqual(updated[-1],3000)
        self.assertGreater(updated[2],3000)
        self.assertLessEqual(max(updated),3480)

    def test_introductory_pause_is_a_fallback(self):
        from experiments.archive.breath_group import plan_breaks
        from unittest.mock import patch

        tree = (("ADP",2,"case"),("DET",2,"det"),("NOUN",6,"obl"),("ADP",4,"case"),
                ("NOUN",2,"nmod"),("PRON",6,"nsubj"),("VERB",-1,"root"),("ADV",6,"advmod"))
        text = "Stay. After the celebration in London she travelled home."
        with patch('experiments.archive.break_net.cut',return_value=None) as choose:
            model = dict(layers=[],intro_ms=120)
            parse = lambda words:tree
            self.assertEqual(plan_breaks(text,parse,model),
                             ("stay. after the celebration in london, she travelled home.",{6:120}))
            self.assertEqual(plan_breaks(text,parse,dict(layers=[]))[1],{})
            ambiguous = tree[:-1]+(("PRON",8,"expl"),("VERB",6,"ccomp"))
            self.assertEqual(plan_breaks("After the celebration in London she thought there was",
                                         lambda words:ambiguous,model)[1],{})
            for value in (True,0,501):
                with self.assertRaises(ValueError):
                    plan_breaks(text,parse,dict(model,intro_ms=value))
            choose.return_value = 3
            self.assertEqual(plan_breaks(text,parse,dict(model,pause_ms=240))[1],{4:240})

    def test_short_or_subordinate_introductions(self):
        from experiments.archive.breath_group import introductory_boundary

        tree = (("ADP",2,"case"),("DET",2,"det"),("NOUN",4,"obl"),
                ("PRON",4,"nsubj"),("VERB",-1,"root"),("ADV",4,"advmod"))
        for text in ("in the car he travelled home","after which celebration he travelled home"):
            self.assertIsNone(introductory_boundary(text.split(),lambda words:tree))

    def test_inventory_only(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"cases.npz"
            np.savez(path,tracks=[6],sizes=[1],x=np.zeros((1,154)),gaps=[300])
            with self.assertRaises(ValueError):
                train(path)
        for name in ("breath_choice","reading_rate"):
            with self.assertRaises(ValueError):
                audit_bank(None,dict(units=[],phrase_model={name:dict(tracks=[6])}),{6})

    def test_clock_edges(self):
        self.assertEqual(scale(dict(factor=1.05),[50,200,400,70]),[50,210,420,70])
        for factor in (0.,float("nan"),2.):
            with self.assertRaises(ValueError):
                scale(dict(factor=factor),[50,200,70])

    def test_positions_keep_written_commas(self):
        words,marks = positions("She left, however, before dawn.")
        self.assertEqual(words,"she left however before dawn".split())
        self.assertEqual(marks[2],",")
        self.assertEqual(marks[3],",")
