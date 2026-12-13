# SPDX-License-Identifier: GPL-3.0-only

import unittest

from experiments.archive.playback_contract import playback_patch
from experiments.archive.midi_speech import play_notes
from experiments.archive.bank import CHANNEL


class Contract(unittest.TestCase):
    def setUp(self):
        self.unit = dict(file="a.wav", selector=42, key=60, velocity=97, frames=2000,
                         track=1, phones=["a", "a"], loop=[500, 900])
        self.bank = dict(bend_range=3, units=[self.unit], phrase_model={"hidden": 12})

    def test_projection(self):
        patch = playback_patch(self.bank)
        self.assertEqual(playback_patch(patch), patch)
        self.assertNotIn("phrase_model", patch)
        self.assertNotIn("phones", patch["units"][0])
        msgs = [(0, (0x90 | CHANNEL, 60, 97)), (5000, (0x80 | CHANNEL, 60, 0))]
        self.assertEqual(play_notes(msgs, patch), play_notes(msgs, self.bank))

    def test_unsupported(self):
        for change in [dict(playback_version=2), dict(units=[self.unit]*2),
                       dict(units=[dict(self.unit, storage_rate=22050)]),
                       dict(units=[dict(self.unit, velocity=126)]), dict(bend_range=9)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                playback_patch({**self.bank, **change})
