# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from inference.models.reading_upper import Upper, project


class UpperTest(unittest.TestCase):
    def test_selective_gate_and_batch_shape(self):
        for harmonic in (False, True):
            net = Upper(harmonic, 8)
            with torch.no_grad():
                net.net[-1].bias.fill_(1.)
            hz = torch.tensor([[200., 385., 440., 490.]])
            tone = 5*(hz/194).log()
            mel = torch.randn(1, 4, 80)
            voice = torch.tensor([[8., 8., 8., -15.]])
            z = net(mel, tone, voice)
            self.assertTrue(torch.equal(z[:, :2], mel[:, :2]))
            self.assertTrue(torch.all(z[:, 2]-mel[:, 2] > .99))
            self.assertTrue(torch.allclose(z[:, 3], mel[:, 3], atol=1e-6))
            torch.testing.assert_close(net(mel[0], tone[0], voice[0]), z[0])

    def test_identity_at_initialization(self):
        mel = torch.randn(2, 20, 80)
        for harmonic in (False, True):
            net = Upper(harmonic, 8)
            tone = torch.ones(2, 20)*4.5
            self.assertTrue(torch.equal(net(mel, tone, tone), mel))

    def test_neutral_and_quiet_not_projected(self):
        for text in ('“Wait,” she whispered.', '“What?” he said.', 'I shouted at him.',
                     '“Stop!”\n\nHe cried.'):
            sentinel = object()
            self.assertIs(project(None, sentinel, text, False, {}), sentinel)
