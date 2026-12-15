# SPDX-License-Identifier: GPL-3.0-only
import unittest

from experiments.evaluation.vits_continuation_vote import MODELS, prompts, summarize


class ContinuationVoteTest(unittest.TestCase):
    def rows(self, choices):
        a, b = MODELS
        return [(key, a, b, vote) for key, vote in zip(prompts(), choices, strict=True)]

    def test_no_interim_analysis(self):
        self.assertEqual(summarize(self.rows(["a"]*71+[None])), {"pending": 1})

    def test_abstentions_and_sides(self):
        rows = self.rows(["b"]*38+["a_good"]*22+["tie"]*5+["both_bad"]*7)
        key, a, b, vote = rows[38]
        rows[38] = (key, b, a, vote)
        result = summarize(rows)
        self.assertEqual(result["decisive"], 60)
        self.assertEqual(result["continuation_share"], 39/60)
        self.assertEqual(result["counts"]["both_bad"], 7)
        self.assertLess(result["two_sided_p"], .05)
        self.assertGreater(result["exact_interval"][0], .5)

    def test_no_decisions_or_invalid_panel(self):
        rows = self.rows(["both_bad"]*72)
        self.assertNotIn("two_sided_p", summarize(rows))
        with self.assertRaises(ValueError):
            summarize(rows[:-1]+rows[:1])
