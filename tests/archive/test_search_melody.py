# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.clean_entry import taper
from experiments.archive.measure_pitch_transfer import inventory_positions
from experiments.archive.pitch_feedback import lift
from experiments.archive.search_melody import motion_error, transport


class RegisterSearchTests(unittest.TestCase):
    def test_lift(self):
        pitch = np.zeros(300)
        t = np.arange(300)*176
        starts = [0,t[150]]
        curve = lift(pitch,pitch,t,starts,[0,0,90,0])
        self.assertAlmostEqual(curve[0],90.)
        self.assertAlmostEqual(curve[150],90.)
        self.assertAlmostEqual(curve[100],90*np.exp(-t[100]/(.36*RATE)))
        register = np.where(t<t[150],80.,-80.)
        change = lift(pitch,register,t,starts,[.5,0,0,0])
        self.assertAlmostEqual(change[0],40.)
        self.assertAlmostEqual(change[-1],0.)
        muted = lift(pitch+np.nan,register,t,starts,[.5,0,90,15])
        np.testing.assert_array_equal(muted,0.)

    def test_pitch_cost_and_word_limits(self):
        x = np.zeros(24)
        y = np.repeat([50.,-50.],12)
        self.assertEqual(motion_error(x,x),0.)
        self.assertEqual(motion_error(x,y),50.)
        self.assertGreater(motion_error(x,np.tile([50.,-50.],12)),50.)
        self.assertGreater(motion_error(x,x+np.nan),50.)

    def test_clock_mapping(self):
        def score(times):
            return dict(events=[dict(at=t,file=str(i)) for i,t in enumerate(times)],frames=500)
        a,b = score([0,200,300]),score([0,190,320])
        np.testing.assert_array_equal(transport([100,200,250,400],a,b),[95,190,255,410])
        with self.assertRaises(ValueError):
            transport([100],a,score([0,100]))

    def test_missing_alignment(self):
        self.assertEqual(inventory_positions("then i should return".split(),"then should return".split()),
                         {0:0,2:1,3:2})

    def test_prevoicing_noise(self):
        unit = dict(phones=["#","n"],start=80,stop=2450)
        pcm = np.r_[np.tile([200,-200],440),np.full(1700,550)].astype("<i2")
        cleaned = taper(unit,pcm)
        np.testing.assert_array_equal(cleaned[:600],0)
        np.testing.assert_array_equal(cleaned[1300:],pcm[1300:])
        for extra in (dict(phones=["#","s"]),dict(inhale=True),dict(loop=[100,200])):
            self.assertIs(taper(dict(unit,**extra),pcm),pcm)
        tone = np.full(len(pcm),250,dtype="<i2")
        self.assertIs(taper(unit,tone),tone)
