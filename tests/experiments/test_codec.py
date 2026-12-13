# SPDX-License-Identifier: GPL-3.0-only
"""Acoustic residual decoder invariants."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class CodecTests(unittest.TestCase):
    def test_subspace_indices_and_recovery(self):
        import torch
        from inference.models.reading_codec import lookup, nearest
        centres = torch.randn(4, 64, 4)
        ids = torch.tensor([[[0, 1, 2, 3], [63, 62, 61, 60]]])
        recovered = lookup(ids, centres)
        for g in range(4):
            torch.testing.assert_close(recovered[..., g::4], centres[g, ids[..., g]])
        self.assertTrue(torch.equal(nearest(recovered, centres), ids))

    def test_soft_equals_hard_for_certain_codes(self):
        import torch
        from inference.models.reading_codec import Acoustic
        net = Acoustic(8, "codes")
        net.basis.normal_()
        net.centres.normal_()
        raw = torch.full((2, 5, 4, 64), -100.)
        raw[..., 5] = 100.
        raw = raw.flatten(-2)
        torch.testing.assert_close(net.decode(raw), net.decode(raw, hard=True))

    def test_masked_frames_cannot_affect_speech(self):
        import torch
        from inference.models.reading_codec import Acoustic
        for mode in ("direct", "latent", "codes"):
            net = Acoustic(8, mode, width=12).eval()
            net.basis.normal_()
            net.centres.normal_()
            torch.nn.init.normal_(net.output.weight, std=.1)
            h, mel = torch.randn(2, 17, 8), torch.randn(2, 17, 80)
            valid = torch.arange(17)[None] < torch.tensor([[10], [17]])
            y = net(h, mel, valid)
            h[~valid] = 300
            torch.testing.assert_close(net(h, mel, valid), y)
            torch.testing.assert_close(y[~valid], mel[~valid])
            torch.testing.assert_close(y[:1, :10], net(h[:1, :10], mel[:1, :10], valid[:1, :10]))

    def test_direct_and_latent_initially_preserve_parent(self):
        import torch
        from inference.models.reading_codec import Acoustic
        for mode in ("direct", "latent"):
            net = Acoustic(8, mode)
            h, mel = torch.randn(2, 10, 8), torch.randn(2, 10, 80)
            torch.testing.assert_close(net(h, mel, torch.ones(2, 10, dtype=torch.bool)), mel)
