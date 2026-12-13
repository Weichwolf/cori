# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.archive.book_cases import audit_bank
from experiments.archive.measure_vowel_register import contrasts, paired_interval
from experiments.archive.search_melody import settings
from experiments.archive.vowel_register import adjust, estimate, predictors, signature


class VowelRegisterTests(unittest.TestCase):
    def test_relative_vowels(self):
        words = [(1,3,"ladder"),(4,4,"a")]
        phones = list("#adəə#")
        lengths = [2000]*6
        hz = [214.,220.]
        stress = {("ladder",2):0}
        goal = [0.,214.,214.,214.,220.,0.]
        rows = list(predictors(words,phones,lengths,hz,stress))
        self.assertEqual([i for i,_ in rows],[1,3,4])
        weights = np.zeros(len(rows[0][1]))
        weights[14] = 480
        model = dict(weights=weights.tolist())
        args = words,phones,lengths,goal,stress
        result = adjust(model,*args)
        np.testing.assert_allclose(result,[0.,214*2**.1,214*2**.05,214.,220.,0.])
        self.assertEqual(adjust(dict(model,gain=0.),*args),goal)
        boosted = adjust(dict(model,contrast=2.),*args)
        np.testing.assert_allclose(boosted,[0.,214*2**.15,214*2**.05,214*2**-.05,220.,0.])
        limited = adjust(dict(model,gain=3.,limit=180),*args)
        self.assertAlmostEqual(limited[1],214*2**.15)
        for change in (dict(gain=-1.),dict(limit=float("nan"))):
            with self.assertRaises(ValueError):
                adjust(dict(model,**change),*args)

    def test_matrix_signature(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            clips = path/"clips.json"
            clips.write_text("[]")
            original = signature(path,path)
            clips.write_text('[{"track":1}]')
            changed = signature(path,path)
            self.assertNotEqual(original,changed)
            (path/"phrase-model.json").write_text("{}")
            self.assertNotEqual(changed,signature(path,path))

    def test_tracks(self):
        for tracks in ([],[6],[1,6],[1,13]):
            with self.assertRaises(ValueError):
                audit_bank(None,dict(units=[],phrase_model=dict(vowel_register=dict(tracks=tracks))),{6,13})
        with self.assertRaises(ValueError):
            estimate((np.array([5,6]),np.ones((2,3)),np.ones(2)),12.)

    def test_complete_comparisons(self):
        def data(values):
            return {("one",(0,"visiting",("ɪ","ɪ","ɪ"),j)):v for j,v in enumerate(values)}
        stress = {("visiting",3):0}
        rows = [data([200,50,-50]),data([120,10,30])]
        np.testing.assert_allclose(list(contrasts(rows,stress)),[[200.,100.]])
        self.assertEqual(list(contrasts(rows+[data([200,50])],stress)),[])

    def test_paired_passages(self):
        # Individual changes vary, but each passage improves by 20 cents.
        interval = paired_interval([[0,50,10],[0,50,50],[0,30,10]],["a","a","b"])
        np.testing.assert_allclose(interval,[[-20],[-20]])

    def test_search_settings(self):
        model = dict(vowel_register=dict(gain=1.,tracks=[1]))
        out = settings([.2,.1,10.,0.,1.,2.,330.],model)
        self.assertEqual(out["vowel_register"],dict(gain=2.,limit=330.,tracks=[1]))
        self.assertEqual(model["vowel_register"]["gain"],1.)
        self.assertNotIn("vowel_register",settings([0.]*5))
