# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks for the four frozen evaluation splits."""

import json
import unittest

from tools.corpus import NAMES, ROOT, check_split


class FrozenSplits(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / "protocol/guide-to-men.json").read_bytes())
        self.rows = [dict(row) for row in self.protocol["blind_excerpts"]]
        self.aligned = {row["id"] for row in self.rows}

    def test_all_published_excerpts(self):
        for book in NAMES:
            with self.subTest(book=book):
                protocol = json.loads((ROOT / "protocol" / f"{book}.json").read_bytes())
                rows = list(protocol["blind_excerpts"])
                if book == "frankenstein":
                    rows.append({"track": 6, "id": "06-0000", "role": "holdout"})
                check_split(book, rows, protocol, {r["id"] for r in rows})

    def test_one_leaked_clip_from_otherwise_reserved_chapter(self):
        self.rows.append({"track": 103, "id": "103-9999", "role": "inventory"})
        with self.assertRaisesRegex(ValueError, "role"):
            check_split("guide-to-men", self.rows, self.protocol, self.aligned)

    def test_missing_grid(self):
        self.aligned.pop()
        with self.assertRaisesRegex(ValueError, "frozen passage"):
            check_split("guide-to-men", self.rows, self.protocol, self.aligned)

    def test_changed_transcript(self):
        self.rows[0]["text"] += " extra"
        with self.assertRaisesRegex(ValueError, "frozen passage"):
            check_split("guide-to-men", self.rows, self.protocol, self.aligned)
