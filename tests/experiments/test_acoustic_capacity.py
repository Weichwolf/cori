# SPDX-License-Identifier: GPL-3.0-only

import unittest

import torch

from inference.cli import load_network
from inference.models.reading_net import Reading
from inference.models.reading_spectral_context import SpectralContext


class SpectralContextTest(unittest.TestCase):
    def test_checkpoint_load_preserves_the_parent_at_initialization(self):
        state = dict(kind="reading", vocab={"#": 1, "a": 2}, width=16, attention=False)
        parent = Reading(3, 16, attention=False).eval()
        state["net"] = parent.state_dict()
        extension = SpectralContext(16, 24, silence=1)
        state["spectral_context"] = dict(width=24, weights=extension.state_dict())
        candidate = load_network(state)
        features = torch.randn(2, 21, parent.features+12)
        features[..., :5] = 2
        valid = torch.ones(2, 21, dtype=torch.bool)
        with torch.no_grad():
            for before, after in zip(parent(features, valid), candidate(features, valid), strict=True):
                torch.testing.assert_close(before, after, atol=0., rtol=0.)

    def test_padding_keeps_valid_frames_and_silence_unchanged(self):
        model = SpectralContext(16, 24, silence=1).eval()
        hidden = torch.randn(1, 19, 16)
        mel = torch.randn(1, 19, 80)
        phones = torch.full((1, 19), 2)
        phones[:, 3:6] = 1
        voice = torch.ones(1, 19)
        valid = torch.ones(1, 19, dtype=torch.bool)
        with torch.no_grad():
            model.output[-1].weight.normal_(0., .03)
            short = model(hidden, mel, valid, phones, voice)
            mask = torch.zeros(2, 35, dtype=torch.bool)
            mask[0, :19] = True
            padded = model(
                torch.nn.functional.pad(hidden, (0, 0, 0, 16, 0, 1)),
                torch.nn.functional.pad(mel, (0, 0, 0, 16, 0, 1)),
                mask,
                torch.nn.functional.pad(phones, (0, 16, 0, 1)),
                torch.nn.functional.pad(voice, (0, 16, 0, 1)),
            )
        self.assertFalse(torch.equal(short, mel))
        self.assertTrue(torch.isfinite(padded).all())
        torch.testing.assert_close(padded[:1, :19], short, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(short[:, 3:6], mel[:, 3:6], atol=0., rtol=0.)
