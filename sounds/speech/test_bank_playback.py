# SPDX-License-Identifier: GPL-3.0-only
"""One-part catalogue and serialized playback checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bank import RATE, write_sample
from tools.check_bank import check_addresses, exercise, header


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
