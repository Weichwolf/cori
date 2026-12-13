# SPDX-License-Identifier: GPL-3.0-only
"""One-part catalogue and serialized playback checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.archive.bank import RATE, write_sample
from experiments.archive.check_bank import check_addresses, exercise, header


class BankPlayback(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.unit = dict(file="sample.wav", selector=42, velocity=97, key=60, frames=4410)
        self.bank = dict(units=[self.unit], catalogues=1)
        t = np.arange(self.unit["frames"]) / RATE
        wave = np.rint(2000 * np.sin(2 * np.pi * 200 * t)).astype("<i2")
        self.path = self.directory / self.unit["file"]
        write_sample(self.path, wave.tobytes(), self.unit["key"])

    def test_reject_wrong_root_key_and_truncated_sample(self):
        data = self.path.read_bytes()
        header(data, self.unit)
        with self.assertRaisesRegex(ValueError, "header"):
            header(data, dict(self.unit, key=61))
        with self.assertRaisesRegex(ValueError, "length"):
            header(data[:-2], self.unit)

    def test_reject_wrong_velocity_and_duplicate_address(self):
        check_addresses(self.bank)
        self.unit["velocity"] = 98
        with self.assertRaisesRegex(ValueError, "one-part"):
            check_addresses(self.bank)
        self.unit["velocity"] = 97
        self.bank["units"].append(dict(self.unit, file="other.wav"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_addresses(self.bank)

    def test_direct_and_looped_playback(self):
        direct = exercise(self.directory, self.bank, self.directory)
        self.bank["bend_range"] = 2
        self.unit["loop"] = [450, 1111]
        looped = exercise(self.directory, self.bank, self.directory)
        self.assertNotEqual(direct, looped)

    def test_reject_silent_playback(self):
        write_sample(self.path, bytes(2 * self.unit["frames"]), self.unit["key"])
        with self.assertRaisesRegex(ValueError, "Silent"):
            exercise(self.directory, self.bank, self.directory)

    def test_joinable_units_use_different_keys(self):
        from experiments.archive.finish_bank import distribute
        units = [dict(selector=s, key=k, phones=p) for s, k, p in
                 [(42, 8, "dj"), (42, 9, "oa"), (43, 8, "ju"), (43, 9, "ab")]]
        self.assertEqual(distribute(units), 0)
        self.assertNotEqual(units[0]["key"], units[2]["key"])
        self.assertEqual(len({(u["selector"], u["key"]) for u in units}), 4)

    def test_sustain_phase_and_header(self):
        from experiments.archive.finish_bank import sustain
        from experiments.archive.intonation import TAPS
        t = np.arange(RATE) / RATE
        audio = np.rint(5000 * np.sin(2 * np.pi * 200 * t)).astype("<i2")
        unit, pcm = sustain(audio, "a", 1, RATE // 2)
        unit.update(key=60, file=self.path.name)
        write_sample(self.path, pcm.tobytes(), 60)
        header(self.path.read_bytes(), unit)
        pcm[unit["loop"][1]-TAPS] += 1
        write_sample(self.path, pcm.tobytes(), 60)
        with self.assertRaisesRegex(ValueError, "loop return"):
            header(self.path.read_bytes(), unit)
        self.assertIsNone(sustain(np.zeros_like(audio), "a", 1, RATE // 2))

    def test_reject_reserved_training_data(self):
        from experiments.archive.finish_bank import vowels
        (self.directory / "clips.json").write_text('[{"role":"inventory","track":6}]')
        with self.assertRaisesRegex(ValueError, "isolated inventory"):
            vowels(self.directory, set())
