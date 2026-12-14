# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.evaluation.vits_matched import phone_regions
from experiments.evaluation.vits_panel import extend_frozen, verify_frozen, write_manifest


class VitsPanel(unittest.TestCase):
    def test_impulse_locations_keep_phone_edges_and_periodic_flags_separate(self):
        phones = [(0., .10, ""), (.10, .20, "tʰ"), (.20, .32, "ˈɪ"), (.33, .44, "s")]
        flags = [dict(time_seconds=time, repeats_at_voice_period=periodic) for time, periodic in (
            (.03, False), (.16, False), (.21, False), (.27, False), (.29, True), (.325, False),
        )]
        self.assertEqual(dict(phone_regions(flags, phones)), {
            "pause": 1, "consonant": 1, "vowel edge": 1, "vowel interior": 1, "periodic": 1,
            "outside phone": 1,
        })

    def test_carries_only_verified_audio_and_original_model_metadata(self):
        data = {"example": (1, 0, "A sentence.", ["a", "sentence"])}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            previous = root/"previous"
            previous.mkdir()
            (previous/"text.json").write_text(json.dumps(data))
            models = {"cori": {"weights": "prior"}, "old": {"weights": "unused"}}
            for label in models:
                (previous/label).mkdir()
                (previous/label/"example.wav").write_bytes(label.encode())
            write_manifest(previous, data, models)

            new = root/"new"
            extend_frozen(new, data, previous, ("cori",), {})
            self.assertEqual(verify_frozen(new, data)["models"], {"cori": models["cori"]})
            self.assertEqual((new/"cori/example.wav").read_bytes(), b"cori")
            self.assertFalse((new/"old").exists())

            (previous/"cori/example.wav").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Frozen render is incomplete or changed"):
                extend_frozen(root/"damaged", data, previous, ("cori",), {})
            self.assertFalse((root/"damaged").exists())


if __name__ == "__main__":
    unittest.main()
