# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.archive.book_cases import audit_bank
from experiments.archive.expressive_midi import HOP
from experiments.archive.sample_onsets import WHEEL_CENTER, guard_limits
from experiments.archive.wheel_residual import apply, basis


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
        from experiments.archive.wheel_residual import smooth, temper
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

    def test_wheel_adjoint_includes_padding(self):
        from experiments.archive.pitch_feedback import wheel_adjoint, wheel_response
        rng = np.random.default_rng(14)
        for n in (1,4,55):
            x,y = rng.normal(size=(2,n))
            self.assertAlmostEqual(wheel_response(x)@y,x@wheel_adjoint(y))

    def test_steady_preserves_glides_and_guards(self):
        from experiments.archive.pitch_feedback import wheel_response
        from experiments.archive.wheel_residual import steady
        zero = np.zeros(100)
        _,_,limits,_ = self.inputs(zero)
        limits = limits*300/WHEEL_CENTER
        for pitch in (np.arange(100)*3.,-np.arange(100)*4.,zero+np.nan,
                      np.where(np.arange(100)<50,200.,-200.)):
            np.testing.assert_array_equal(steady(pitch,zero,zero,limits,24),zero)
        pitch = 150*np.exp(-((np.arange(100)-50)/4)**2)
        adjusted = steady(pitch,zero,zero,limits,24)
        self.assertLess(np.ptp(pitch+wheel_response(adjusted)),np.ptp(pitch))
        self.assertTrue(np.all((adjusted>=limits[0])&(adjusted<=limits[1])))
        self.assertEqual(adjusted[-1],0.)
        anchored = steady(pitch,zero,zero,limits,24,anchor=12)
        from scipy.ndimage import gaussian_filter1d
        self.assertLess(np.linalg.norm(gaussian_filter1d(anchored,4)),
                        np.linalg.norm(gaussian_filter1d(adjusted,4)))

    def test_reversal_settings_and_resampling(self):
        from experiments.archive.vowel_motion import reversal_summary
        from experiments.archive.wheel_residual import steady
        for args in ((0,), (np.nan,), (True,), (24,2), (24,15,-1)):
            with self.assertRaises(ValueError):
                steady(None,None,None,None,*args)
        keys = [("a",1),("a",2),("b",1)]
        change = reversal_summary(keys,np.array([-10.,-20.,0.]))
        self.assertEqual(change,dict(mean=-10.,passages=2,interval=[-15.,0.]))

    def test_turn_penalty_requires_a_nearby_attack(self):
        from experiments.archive.wheel_residual import steady
        zero = np.zeros(100)
        pitch = 150*np.exp(-((np.arange(100)-50)/4)**2)
        bounds = np.full((2,100),300.)
        bounds[0] *= -1
        bounds[:,-1] = 0.
        np.testing.assert_array_equal(steady(pitch,zero,zero,bounds,48,attack_only=True),zero)
        bounds[:,49:52] *= .15
        wheel = steady(pitch,zero,zero,bounds,48,attack_only=True)
        self.assertGreater(abs(wheel).max(),1.)
        self.assertLessEqual(abs(wheel[49:52]).max(),45.)
        self.assertEqual(wheel[-1],0.)
        with self.assertRaises(ValueError):
            steady(pitch,zero,zero,bounds,48,attack_only=1)

    def test_attack_reversals(self):
        from experiments.archive.attack_motion import excess
        pitch = np.array([[0.,10,20,30,40],[0.,10,20,10,0],[0.,10,np.nan,10,0]])
        np.testing.assert_equal(excess(pitch),[0.,40.,np.nan])
