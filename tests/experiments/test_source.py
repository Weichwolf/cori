# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for pitch-synchronous measurements and pronunciation repairs."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Neural speech lab")
class SourceTests(unittest.TestCase):
    def test_balance(self):
        import torch
        from inference.models.reading_source import energies
        for rate in (16000,22050):
            t = torch.arange(round(rate*.04))/rate
            sine = (t*200*2*torch.pi).sin()
            noise = torch.randn(len(t),generator=torch.Generator().manual_seed(489))
            p,c = energies(torch.stack([sine,noise,torch.zeros_like(t)]),rate)
            self.assertTrue(torch.isfinite(p).all())
            self.assertAlmostEqual(float(p[0].sum()), .5, places=2)
            self.assertGreater(float(c[0]), .98)
            self.assertGreater(float(p[0,0,0]), .45)
            self.assertLess(float(c[1]), .4)
            self.assertEqual(float(p[2].sum()), 0.)

    def test_render(self):
        import torch
        from inference.models.reading_source import Balance, render
        frames = 40
        audio = (torch.arange(frames*256)*2*torch.pi*200/22050).sin()
        for split in (True, False):
            gain = Balance(48,split)(torch.zeros(frames,80),torch.ones(frames,2))
            self.assertEqual(gain.shape,(frames,6,2))
            self.assertTrue(torch.equal(render(audio,gain),audio))
        y = render(audio,torch.full_like(gain,3.))
        self.assertAlmostEqual(float(y[1000:-1000].norm()/audio[1000:-1000].norm()),10**.15,places=2)
        with self.assertRaises(ValueError):
            render(audio[:-1],gain)

    def test_reuben(self):
        from inference.cli import pronounce, LEXICON_REPAIRS
        original, repaired = LEXICON_REPAIRS["reuben"]
        vocab = {p:i for i,p in enumerate(dict.fromkeys(("#",*original,*repaired)),1)}
        def phones(lex, variants=None):
            x,_ = pronounce("Reuben",{"reuben":lex},vocab,clauses=True,variants=variants)
            return x[1:-1,2].tolist()
        self.assertEqual(phones(original), [vocab[p] for p in ("ɹ","ʉː","b","ə","n")])
        self.assertEqual(phones(repaired[:-1]), [vocab[p] for p in repaired[:-1]])
        self.assertEqual(phones(original,{"reuben":original[:-1]}), [vocab[p] for p in original[:-1]])
