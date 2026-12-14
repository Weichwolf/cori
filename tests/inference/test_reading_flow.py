# SPDX-License-Identifier: GPL-3.0-only
"""Check protected contextual Mel playback with deterministic sampling."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestContextualFlow(unittest.TestCase):
    def test_preserves_low_bands_and_silent_frames(self):
        import torch
        from inference.models.reading_flow import Flow

        mel = torch.full((1, 20, 80), -3.)
        hidden = torch.ones(1, 20, 4)
        prosody = torch.ones(1, 20, 2)
        active = torch.ones(1, 20, dtype=torch.bool)
        active[:, 8:12] = False
        with torch.inference_mode():
            flow = Flow(8, pitched=True, protect=True, channels=4).eval()
            first = flow.sample(mel, active, .35, steps=3, prosody=prosody, hidden=hidden)
            second = flow.sample(mel, active, .35, steps=3, prosody=prosody, hidden=hidden)
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            torch.testing.assert_close(first[..., :21], mel[..., :21], rtol=0, atol=0)
            torch.testing.assert_close(first[~active], mel[~active], rtol=0, atol=0)
            self.assertFalse(torch.equal(first[active], mel[active]))

    def test_direct_playback_has_one_deterministic_pass(self):
        import torch
        from inference.models.reading_flow import Flow

        flow = Flow(8, protect=True, channels=4, direct=True).eval()
        mel = torch.full((1, 10, 80), -3.)
        active = torch.ones(1, 10, dtype=torch.bool)
        hidden = torch.ones(1, 10, 4)
        with torch.inference_mode():
            flow.out.bias.fill_(1.)
            estimate = flow.sample(mel, active, 1., steps=6, hidden=hidden)
        torch.testing.assert_close(estimate, flow.apply_residual(mel, torch.ones_like(mel), active))
