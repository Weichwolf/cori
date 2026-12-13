# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from experiments.archive.breath import cc_tables, scale_controllers
from experiments.archive.voice_search import colour, gains, HIGH, LOW, population, START


class VoiceSearchTests(unittest.TestCase):
    def test_controller_identity_and_limits(self):
        with self.assertRaises(ValueError):
            cc_tables(-1,147)
        for table in cc_tables(8,100).values():
            self.assertEqual(table,list(range(128)))
        events = [(0,[176,2,80]),(3,[176,2,120]),(4,[176,53,8]),(5,[144,2,120]),
                  (6,[224,53,8]),(8,[176,53,0])]
        scale_controllers(events,[7,147])
        self.assertEqual([m[-1] for _,m in events],[80,127,7,120,8,0])

    def test_filter_protection(self):
        x = np.array([0,20,*([30800,-22000]*300),20,0],np.int16)
        bands = colour(x,{})
        self.assertTrue(bands.any())
        self.assertFalse(colour(x,dict(loop=(10,20))).any())
        self.assertFalse(colour(x,dict(inhale=True)).any())
        np.testing.assert_array_equal(x+bands@gains(START),x)
        for p in (LOW,HIGH):
            y = x+bands@gains(p)
            self.assertLessEqual(max(abs(y)),32767)
            np.testing.assert_array_equal(y[:10],x[:10])
            np.testing.assert_array_equal(y[-10:],x[-10:])

    def test_search_keeps_incumbent(self):
        def score(p):
            self.assertTrue(np.all((LOW<=p)&(p<=HIGH)))
            self.assertTrue(all(isinstance(x,int) for x in p[4:]))
            return sum((p-LOW)**2)
        history = population(score,5,3,8)
        self.assertEqual(history,population(score,5,3,8))
        self.assertLessEqual(history[-1]["loss"],history[0]["loss"])

    def test_grouped_population(self):
        from experiments.archive.voice_search import bounds
        low,high,start,width = bounds(3)
        self.assertEqual(len(width),16)
        np.testing.assert_array_equal(start,[0]*12+[104,12,8,100])
        def score(p):
            self.assertTrue(np.all((low<=p)&(p<=high)))
            self.assertTrue(all(isinstance(x,int) for x in p[-4:]))
            return sum((p-start)**2)
        history = population(score,611,2,8,groups=3)
        self.assertEqual(history[-1]["params"],start.tolist())

    def test_region_priority(self):
        from experiments.archive.articulation_loss import region
        for phones,expected in [(("k","t"),0),(("k","aj"),1),(("ɪ","ʃ"),2),(("s","t"),2)]:
            self.assertEqual(region(dict(phones=phones)),expected)

    def test_temporal_contrast(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional training dependency")
        from experiments.archive.articulation_loss import components
        from experiments.archive.voice_search import objective, audio_loss
        def probes(sequence):
            level = sequence.flatten().float()
            bands = torch.stack([level,-level],dim=1)
            return bands,bands,bands,level
        x = torch.arange(24).reshape(2,12)
        normal = probes(x)
        reverse = probes(x.flip(1))
        swap = probes(x.flip(0))
        self.assertEqual(float(objective(normal,normal,True)),0)
        self.assertEqual(objective(normal,reverse,False),audio_loss(normal,reverse))
        shape,motion,level,envelope = components(normal,reverse)
        self.assertEqual(float(shape+level),0)
        self.assertGreater(float(motion),0)
        self.assertGreater(float(envelope),0)
        shape,motion,level,envelope = components(normal,swap)
        self.assertGreater(float(shape+level),0)
        self.assertEqual(float(motion+envelope),0)

    def test_cc2_only_verification(self):
        from pathlib import Path
        import tempfile
        from experiments.archive.bank import CHANNEL
        from experiments.archive.measure_cc2 import verify
        from experiments.archive.speech import to_midi
        with tempfile.TemporaryDirectory() as root:
            source,variant = Path(root)/"source",Path(root)/"variant"
            def write(folder,expression,pitch):
                folder.mkdir(exist_ok=True)
                events = [(0,[176|CHANNEL,2,expression]),(5,[224|CHANNEL,0,pitch]),
                          (10,[144|CHANNEL,60,100]),(800,[128|CHANNEL,60,0])]
                to_midi(dict(frames=1000,messages=events),folder/"case.mid")
            write(source,90,64)
            write(variant,96,64)
            self.assertEqual(verify(source,variant,159),({"case"},1))
            write(variant,96,65)
            with self.assertRaises(ValueError):
                verify(source,variant,159)
