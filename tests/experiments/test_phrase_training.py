# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.archive.speech import prepare_lexicon, add_stream_pronunciations
from experiments.archive.train_phrase_gpu import split


class PhraseTraining(unittest.TestCase):
    def test_chapter_separation(self):
        y = np.array([[.2, 15], [.1, -30], [0., np.nan]])
        test = split(np.array([1, 5, 5]), y)
        self.assertEqual(test.tolist(), [False, True, True])
        with self.assertRaisesRegex(ValueError, "inventory"):
            split(np.array([6, 5, 1]), y)
        with self.assertRaisesRegex(ValueError, "voicing"):
            split(np.array([1, 1, 5]), y)

    @patch('experiments.archive.speech.shutil.which', return_value="espeak-ng")
    @patch('experiments.archive.speech.subprocess.run', return_value=SimpleNamespace(stdout="p_ɒ_d_k_ɑː_s_t\n"))
    def test_default_batch_and_stream_fallback(self, run, which):
        with TemporaryDirectory() as tmp:
            dictionary = Path(tmp)/"empty.dict"
            dictionary.write_text("")
            batch = prepare_lexicon("podcast", dictionary, None)
            voice = SimpleNamespace(bank={}, lexicon={})
            add_stream_pronunciations(voice, "podcast")
            self.assertEqual(voice.lexicon["podcast"], batch["podcast"])
            self.assertEqual(len(batch["podcast"]), 7)
            self.assertEqual(run.call_count, 2)
