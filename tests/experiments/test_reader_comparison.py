# SPDX-License-Identifier: GPL-3.0-only

import unittest

import numpy as np


class ReaderComparisonTest(unittest.TestCase):
    def test_all_staves_excluded_and_numbered(self):
        from training.corpus.corpus_split import EXCLUDED
        from training.corpus.prepare_willows import EDITIONS, edition_sections

        project, _, offset, held, count = EDITIONS["carol"]
        self.assertEqual((project, offset, count), ("9239", 900, 5))
        self.assertEqual(held, set(range(901, 906)))
        self.assertTrue(held <= EXCLUDED)
        text = "".join(f"STAVE {n}:  TITLE\nStory--here.\n" for n in ("I", "II", "III", "IV", "V"))
        end = "*** END OF THE PROJECT GUTENBERG EBOOK"
        self.assertEqual(edition_sections(text+end, "carol"), ["Story — here."]*5)
        for invalid in (text, text.replace("STAVE III:", "STAVE II:")+end):
            with self.assertRaises(ValueError):
                edition_sections(invalid, "carol")

    def test_auditory_profile_ignores_level(self):
        from experiments.evaluation.reader_comparison import profile

        x = np.sin(2*np.pi*240*np.arange(3200)/16000)
        p = profile(x)
        self.assertAlmostEqual(p.sum(), 1)
        np.testing.assert_allclose(profile(x*.5), p)
        self.assertGreater(profile(np.sin(2*np.pi*3200*np.arange(3200)/16000)).argmax(), p.argmax())
        with self.assertRaises(ValueError):
            profile(np.zeros(180))
