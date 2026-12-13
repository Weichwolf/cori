# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from experiments.archive.edge_register import errors, fit, joins, validate


class EdgeRegisterTests(unittest.TestCase):
    def setUp(self):
        self.units = {"a":dict(phones=["t","a"],pitch_end=214),
                      "b":dict(phones=["a","a"],pitch_start=214,loop=[50,100]),
                      "c":dict(phones=["a","m"],pitch_start=214)}
        self.notes = [["a",[0,240]],["b",[240,240]]]

    def test_fixed_loop_and_coupling(self):
        edge, = joins([dict(track=2,id="02-0001",notes=self.notes)],self.units)
        self.assertAlmostEqual(edge[-1],1200*np.log2(240/214))
        free = fit([edge]*20,self.units,0.)
        tied = fit([edge]*20,self.units,5.)
        self.assertAlmostEqual(tied["b",0],214.)
        self.assertTrue(214<tied["a",-1]<free["a",-1]<240)
        for value in (-1.,np.nan):
            with self.assertRaises(ValueError):
                fit([edge],self.units,value)

    def test_single_use_fallback_and_folds(self):
        data = [dict(track=i,id=f"{i:02}-0001",notes=self.notes) for i in range(1,6)]
        edges = list(joins(data,self.units))
        prior = np.mean(list(errors(edges,self.units,{})),axis=0)
        pitch,mismatch = validate(data,self.units,1.)
        self.assertLess(pitch,prior[0])
        self.assertGreater(mismatch,0)
        self.assertEqual(prior[1],0)

    def test_filter_invalid_sources_and_boundaries(self):
        for track in (6,13,22,103,305):
            with self.assertRaises(ValueError):
                list(joins([dict(track=track,id=f"{track:02}-0001",notes=self.notes)],self.units))
        for note in (["b",[]],["b",[0,240]],["a",[240,240]]):
            row = dict(track=1,id="01-0001",notes=[self.notes[0],note])
            self.assertEqual(list(joins([row],self.units)),[])


class FinalHoldTests(unittest.TestCase):
    def test_duration_reward_accounts_for_overshoot(self):
        from experiments.archive.final_hold import bonus
        from experiments.archive.bank import RATE
        model = dict(ms={"i":190})
        self.assertAlmostEqual(bonus(model,"i",.09*RATE,.10*RATE),2.)
        self.assertAlmostEqual(bonus(model,"i",.09*RATE,.15*RATE),1.)
        for measured,added in ((.1,.20),(.2,.05)):
            self.assertEqual(bonus(model,"i",measured*RATE,added*RATE),0.)
        self.assertEqual(bonus(model,"a",.09*RATE,.10*RATE),0.)
        with self.assertRaises(ValueError):
            bonus(dict(ms={"i":-1}),"i",0,0)

    def test_reject_reserved_tracks(self):
        from experiments.archive.book_cases import audit_bank
        for tracks in ([],[6],[1,109]):
            model = dict(final_hold=dict(tracks=tracks))
            with self.assertRaisesRegex(ValueError,"final vowel tracks"):
                audit_bank(None,dict(units=[],phrase_model=model),{6,109})

    def test_training_uses_aligned_multisyllabic_endings(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from experiments.archive.final_hold import train
        rows = [dict(role="inventory",track=1,id=f"01-{i:04}",text="Funny story.") for i in range(25)]
        spans = [("funny",[("ʌ",50),("i",70)]),("story",[("ɒː",130),("i",190)])]
        with TemporaryDirectory() as tmp, patch('experiments.archive.final_hold.aligned',return_value=spans):
            path = Path(tmp)/"clips.json"
            path.write_text(json.dumps(rows))
            self.assertEqual(train(path.parent),dict(tracks=[1],ms={"i":190}))
            rows[-1]["track"] = 13
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                train(path.parent)
