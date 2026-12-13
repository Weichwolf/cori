# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.bend_filter import compensate, groups, inputs, options, slots
from experiments.archive.book_cases import audit_bank
from experiments.archive.measure_bend_filter import verify
from experiments.archive.midi_speech import DIN_FRAMES
from experiments.archive.speech import to_midi


class BendFilterTests(unittest.TestCase):
    def test_inverse_shift(self):
        x = np.tile(np.sin(np.arange(28)),(3,1))
        y = inputs(x,[-120,0,120])
        np.testing.assert_allclose(y[0],-y[2])
        np.testing.assert_array_equal(y[1],0)
        np.testing.assert_allclose(y.mean(1),0,atol=1e-10)
        self.assertTrue(np.any(y))

    def test_filter_choices(self):
        controls,responses = options((104,12),8,24)
        self.assertEqual(len(controls),80)
        self.assertTrue(np.isfinite(responses).all())
        np.testing.assert_allclose(responses[0],0,atol=1e-12)
        with self.assertRaises(ValueError):
            options((104,12),8,128)

    def test_serial_slots(self):
        times = [0,50,100,150,800]
        self.assertIsNone(slots(times,0,180))
        edits = slots(times,0,700)
        self.assertTrue(np.all(np.diff(sorted([*times,*edits]))>=DIN_FRAMES))
        pulses = [(t,[0xb0|CHANNEL,53,v]) for t,v in
                  [(0,8),(500,0),(900,8),(1300,0),(4000,8),(5000,0)]]
        runs,reset = groups(pulses)
        self.assertEqual(len(runs),2)
        self.assertIsNone(reset)
        self.assertEqual(runs[0],(None,[0,2]))
        self.assertGreaterEqual(runs[1][0][0],1300+.03*RATE)
        with self.assertRaises(ValueError):
            groups(pulses[:-1])

    def test_compensation_preserves_reset(self):
        events = [(i*441,[0xb0|CHANNEL,2,v]) for i,v in enumerate((80,75,120,80))]
        x = np.full(2000,2000.)
        compensate(events,x,.5*x)
        self.assertEqual([m[2] for t,m in events],[80,94,127,80])

    def test_inventory(self):
        for tracks in ([],[1,6]):
            data = dict(units=[],phrase_model=dict(bend_filter=dict(bias=[0],tracks=tracks)))
            with self.assertRaisesRegex(ValueError,"bend filter"):
                audit_bank(Path("."),data,{6})

    def test_midi_audit(self):
        with TemporaryDirectory() as root:
            source,variant = Path(root)/"base",Path(root)/"trial"
            source.mkdir()
            variant.mkdir()
            def cc(t,k,v):
                return t,[0xb0|CHANNEL,k,v]
            original = [cc(400,53,8),cc(1400,53,0)]
            to_midi(dict(frames=4000,messages=original),source/"a.mid")
            for t in (1500,3100):
                updated = [cc(200,80,90),*original,cc(t,80,104)]
                to_midi(dict(frames=4000,messages=updated),variant/"a.mid")
                if t==1500:
                    with self.assertRaisesRegex(ValueError,"Audible"):
                        verify(source,variant,(104,12))
                else:
                    self.assertEqual(verify(source,variant,(104,12))[1][80],2)

    def test_fitted_profiles(self):
        from experiments.archive.bend_filter import prediction
        from experiments.archive.fit_bend_filter import fit
        flat = np.zeros((24,28))
        goal = np.tile(np.linspace(-4.,4.,28),(24,1))
        track = np.repeat([1,2],12)
        bend = np.linspace(-150,150,24)
        model = fit(track,bend,goal,flat)
        self.assertEqual(model["tracks"],[1,2])
        predicted = prediction(flat,bend,model)
        self.assertLess(np.linalg.norm(goal-predicted),np.linalg.norm(goal))
        with self.assertRaises(ValueError):
            fit(track+4,bend,goal,flat)
