# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import tempfile
import unittest

from experiments.archive.bank import RATE
from experiments.archive.book_cases import audit_bank
from experiments.archive.boundary_time import adjust, fit, inventory, limit_repeats
from experiments.archive.check_stream import blocks
from experiments.archive.measure_boundary_time import boundaries, metrics
from experiments.archive.vowel_loop import LEAD


class BoundaryTime(unittest.TestCase):
    def setUp(self):
        self.context = [["a","man"],"who",["m","a","n"],[4410,8820,4410],300]
        self.rows = [[i,*self.context,450,330,370] for i in range(1,6)]

    def test_plan_and_sample_targets(self):
        model = fit(self.rows)
        self.assertEqual(model["tracks"],[1,2,3,4,5])
        for share,expected in ((0,450),(.5,465),(1,480)):
            model["source_share"] = share
            values = adjust(model,*self.context)
            self.assertAlmostEqual(sum(values)*1000/RATE,expected,delta=1.)
            self.assertAlmostEqual(values[0]*2,values[1],delta=1)
        with self.assertRaises(ValueError):
            adjust(dict(model,source_share=2),*self.context)

    def test_guard(self):
        with self.assertRaises(ValueError):
            fit([[6,*self.context,400,300,400]])
        for tracks in ([6],[]):
            data = dict(units=[],phrase_model=dict(boundary_time=dict(tracks=tracks)))
            with self.assertRaisesRegex(ValueError,"boundary timing"):
                audit_bank(None,data,{6})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for role,track in (("inventory",218),("holdout",1)):
                (root/"clips.json").write_text(json.dumps([dict(role=role,track=track)]))
                with self.assertRaises(ValueError):
                    inventory(root)

    def test_repeat_budget_at_last_word(self):
        hold = dict(nucleus=True,loop=[100,500],stop=2000,frames=2200)
        seq = [(hold,False),(dict(phones=["a","#"]),True),(dict(phones=["#","i"]),True),
               (hold,False),(dict(phones=["i","#"]),False)]
        result = limit_repeats(seq,1,20)
        self.assertEqual(result[0][0]["stop"],2000)
        self.assertEqual(result[3][0]["stop"],500+LEAD+882)
        self.assertEqual(result[3][0]["frames"],700+LEAD+882)
        self.assertEqual(hold["stop"],2000)
        with self.assertRaises(ValueError):
            limit_repeats(seq,1,-1)

    def test_clause_boundaries(self):
        text = "The last passenger, however, was still asleep."
        model = dict(trailing_commas=["however"],reading_pause=dict(weights={",":[1]}))
        self.assertEqual(list(blocks(text,model)),["The last passenger, however,","was still asleep."])
        labels,cuts = boundaries(text,model)
        self.assertEqual(cuts,[4])
        self.assertEqual(labels[3],"however")
        self.assertEqual(boundaries("The day,",model)[1],[])

    def test_cancellation(self):
        self.assertEqual(metrics(dict(duration_difference_ms=-120),
                                 dict(gap_difference_ms=110,onset_difference_ms=-30)),
                         [-120,120,110,10,30])
