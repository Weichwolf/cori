# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from book_cases import audit_bank
from expressive_midi import HOP
from sample_onsets import WHEEL_CENTER,guard_limits
from wheel_residual import apply,basis


class WheelResidualTests(unittest.TestCase):
    def inputs(self,pitch):
        times = np.arange(len(pitch))*HOP
        score = dict(events=[dict(at=i*HOP,stop=40*HOP) for i in (1,50)],
                     clauses=[dict(first_event=0,before=""),dict(first_event=1,before=",")])
        limits = guard_limits(len(times),HOP,score["events"],96,3)
        bends = np.clip(np.full(len(times),7000),*limits)
        expr = SimpleNamespace(bend_range=3,detune=96,
                     melody=lambda events,t:(np.full(len(t),200.),np.zeros(len(t))))
        x,room = basis(expr,score,times,bends,bends,pitch)
        return x,room,limits,bends

    def test_onset_and_reset(self):
        x,room,limits,bends = self.inputs(np.full(100,100.))
        self.assertEqual(x.shape,(100,14))
        for sign in (-1,1):
            step = apply(x,room,[sign*500]+[0]*13)
            self.assertLessEqual(abs(step).max(),150)
            self.assertGreater(sign*step[20],20)
            updated = bends+np.rint(step*WHEEL_CENTER/300)
            self.assertTrue(np.all((updated>=limits[0])&(updated<=limits[1])))
            self.assertEqual(updated[-1],0)

    def test_unvoiced_and_invalid(self):
        x,room,_,_ = self.inputs(np.full(100,np.nan))
        np.testing.assert_array_equal(apply(x,room,np.ones(14)),0)
        for params in ([],np.full(14,np.nan)):
            with self.assertRaises(ValueError):
                apply(x,room,params)

    def test_forbidden_sources(self):
        for tracks in ([],[1,6]):
            data = dict(units=[],phrase_model=dict(wheel_residual=dict(tracks=tracks)))
            with self.assertRaisesRegex(ValueError,"wheel residual"):
                audit_bank(Path("."),data,{6})

    def test_bounded_smoothing_and_taper(self):
        from wheel_residual import smooth,temper
        x = np.array([-250.,-80.,0.,50.,200.])
        delta = temper(np.zeros_like(x),x,[1.,3.])
        np.testing.assert_allclose(x+delta,[-175.,-80.,0.,50.,125.])
        room = np.array([[-100]*4+[0],[100]*4+[0]])
        step = np.array([0.,80.,-80.,80.,0.])
        fitted = smooth(step,room,8.)
        self.assertLess(np.linalg.norm(np.diff(fitted)),np.linalg.norm(np.diff(step)))
        self.assertEqual(fitted[-1],0.)
        with self.assertRaises(ValueError):
            smooth(step,room,-1.)
        with self.assertRaises(ValueError):
            temper(step,x,[1.,np.nan])
