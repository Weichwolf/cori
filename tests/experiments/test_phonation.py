# SPDX-License-Identifier: GPL-3.0-only
"""Checks for periodicity analysis and local neural excitation."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("scipy"), "Neural speech lab")
class PhonationTests(unittest.TestCase):
    def test_correlation(self):
        import torch
        from experiments.neural.phonation_data import periodicity
        for rate in (16000, 22050):
            t = torch.arange(round(.04*rate))/rate
            wave = (2*torch.pi*200*t).sin()
            noise = torch.randn(t.size(), generator=torch.Generator().manual_seed(483))
            p = periodicity(torch.stack([wave, wave*.01+.1, torch.zeros_like(wave), noise]), rate)
            self.assertGreater(float(p[:2].min()), .995)
            self.assertEqual(float(p[2]), 0)
            self.assertLess(float(p[3]), .3)

    def test_indication(self):
        from inference.models.reading_phonation import indicated
        self.assertEqual(indicated('“No,” he said. “Go now,” she whispered.'),
                         [False]*3+[True]*2+[False]*2)
        self.assertEqual(indicated('“Who’s there?” he said, also whispering.'), [True]*2+[False]*4)
        self.assertFalse(any(indicated('He whispered to me. “Go away.”')))

    def test_locality(self):
        import torch
        from inference.models.reading_phonation import Phonation, change, Aspiration, aspirate
        mel = torch.randn(1, 16, 80)
        pitch = torch.ones(1, 16, 2)
        mask = torch.zeros(1, 16, dtype=torch.bool)
        mask[:, 4:9] = True
        for bins in (12, 80):
            net = Phonation(16, bins)
            self.assertTrue(torch.equal(change(mel, pitch, [net], mask, 1), mel))
            with torch.no_grad():
                net.out[-1].bias.fill_(1.)
            altered = change(mel, pitch, [net], mask, 1)
            self.assertTrue(torch.equal(altered[~mask], mel[~mask]))
            self.assertFalse(torch.equal(altered[mask], mel[mask]))
        air = Aspiration(16)
        base = torch.randn(1, 16*256)
        def decode():
            return aspirate(air, "Test.", mel, pitch, mask, base, .4)
        a, b = decode(), decode()
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a[:, :3*256], base[:, :3*256]))
        self.assertTrue(torch.equal(a[:, 10*256:], base[:, 10*256:]))
