# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
import torch

from inference.models.control_frames import expand
from inference.models.reading_mel_scales import DecoderMelScales, MelScales, mean_by_group, speech_groups


class MelScalesTests(unittest.TestCase):
    def features(self):
        phones = np.zeros((5, 10), dtype=np.float32)
        phones[:, 2] = [1, 5, 5, 7, 1]
        phones[:, 7] = [0, 1, 0, 1, 0]
        x = torch.from_numpy(expand(phones, np.array([3, 2, 4, 3, 2])))
        valid = torch.arange(len(x))[None] < len(x)-1
        return x[None], valid

    def test_units_respect_repeated_phones_and_word_onsets(self):
        x, valid = self.features()
        words, phones, keep = speech_groups(x, valid, 1)
        self.assertEqual(phones[keep].tolist(), [1, 1, 2, 2, 2, 2, 3, 3, 3])
        self.assertEqual(words[keep].tolist(), [0]*6+[1]*3)
        value = torch.where(keep, torch.arange(x.size(1))[None], -100).float()[..., None]
        mean, counts = mean_by_group(value, words, keep)
        self.assertEqual(counts[0, :2].tolist(), [6, 3])
        self.assertEqual(mean[0, :2, 0].tolist(), [5.5, 10.])

    def test_warm_start_matches_parent_and_correction_stays_in_speech(self):
        x, valid = self.features()
        _, _, keep = speech_groups(x, valid, 1)
        hidden = torch.randn(1, x.size(1), 12)
        mel = torch.randn(1, x.size(1), 80)
        for mode in (False, True):
            model = MelScales(12, 8, 1, mode)
            self.assertTrue(torch.equal(model(hidden, mel, x, valid), mel))
            with torch.no_grad():
                model.frame[-1].bias.fill_(1.)
            output = model(hidden, mel, x, valid)
            self.assertTrue(torch.equal(output[~keep], mel[~keep]))
            self.assertTrue(torch.all(output[keep] > mel[keep]))

    def test_early_conditioning_keeps_hidden_dimensions_and_silence(self):
        x, valid = self.features()
        _, _, keep = speech_groups(x, valid, 1)
        hidden = torch.randn(1, x.size(1), 12)
        mel = torch.randn(1, x.size(1), 80)
        model = DecoderMelScales(12, 8, 1, True)
        out, word, phone = model.conditioned(hidden, mel, x, valid)
        self.assertTrue(torch.equal(out, hidden))
        self.assertEqual(word.shape, mel.shape)
        self.assertEqual(phone.shape, mel.shape)
        with torch.no_grad():
            model.frame[-1].bias.fill_(1.)
        out, _, _ = model.conditioned(hidden, mel, x, valid)
        self.assertTrue(torch.equal(out[~keep], hidden[~keep]))
        self.assertTrue(torch.all(out[keep] > hidden[keep]))


if __name__ == "__main__":
    unittest.main()
