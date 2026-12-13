# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks for the four frozen evaluation splits."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from training.corpus.corpus import BOOKS, NAMES, ROOT, check_split, partition_clips
from experiments.archive.book_cases import select_blind
from training.corpus.corpus_split import TRACK_OFFSETS, source_role
from training.corpus.merge_inventory import check_inventory_track


class FrozenSplits(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / "experiments/protocols/guide-to-men.json").read_bytes())
        self.rows = [dict(row) for row in self.protocol["blind_excerpts"]]
        self.aligned = {row["id"] for row in self.rows}

    def test_all_source_roles_match_published_splits(self):
        inventory = json.loads((ROOT / "experiments/protocols/inventory.json").read_bytes())
        for book, label in NAMES.items():
            with self.subTest(book=book):
                offset = TRACK_OFFSETS[book]
                for number in range(1, BOOKS[book][2] + 1):
                    training = offset + number in inventory[label]["tracks"]
                    expected = "inventory" if training else "holdout"
                    self.assertEqual(source_role(book, number), expected)
                    row = {"track": offset + number, "id": f"{offset + number:02}-0000"}
                    if training:
                        check_inventory_track(row)
                    else:
                        with self.assertRaisesRegex(ValueError, "Reserved"):
                            check_inventory_track(row)

    def test_separate_development_and_evaluation_normalization(self):
        rows = [{"id": f"{track:02}-0000", "track": track, "role": role}
                for track, role in [(1, "inventory"), (6, "holdout"), (13, "holdout")]]
        self.assertEqual(partition_clips("frankenstein", rows), {
            "inventory": ["01-0000"], "development": ["06-0000"], "holdout": ["13-0000"]})
        rows[2]["role"] = "inventory"
        with self.assertRaisesRegex(ValueError, "role"):
            partition_clips("frankenstein", rows)

    def test_all_published_excerpts(self):
        for book in NAMES:
            with self.subTest(book=book):
                protocol = json.loads((ROOT / "experiments/protocols" / f"{book}.json").read_bytes())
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

    def test_reviewed_protocol_hashes(self):
        reports = json.loads((ROOT / "experiments/protocols/isolated-inventory.json").read_bytes())
        self.assertEqual(set(reports), set(NAMES))
        for book, report in reports.items():
            with self.subTest(book=book):
                path = ROOT / "experiments/protocols" / f"{book}.json"
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), report["protocol_sha256"])
                modified = json.dumps(json.loads(path.read_bytes())["blind_excerpts"]).encode()
                with self.assertRaisesRegex(ValueError, "manifest"):
                    select_blind(path, modified)

    def test_foreign_chapter_rejected_before_alignment(self):
        row = {"track": 201, "role": "inventory", "id": "201-0000"}
        with self.assertRaisesRegex(ValueError, "does not belong"):
            partition_clips("guide-to-men", [row])

    def test_bank_source_tracks(self):
        from experiments.archive.build_bank import recording_sources

        self.assertEqual(recording_sources([101, 108]), [
            "https://archive.org/details/guidetomen_1002_librivox"])
        self.assertEqual(len(recording_sources([301, 1, 201, 101, 302])), 4)
        for tracks in ([], [6], [1, 109], [200], [350]):
            with self.assertRaises(ValueError):
                recording_sources(tracks)

    def test_reference_cut_detects_shift_and_wrong_rate(self):
        from training.corpus.verify_cuts import compare_pcm

        with TemporaryDirectory() as directory:
            path = Path(directory) / "cut.wav"
            raw = bytes(range(100))
            with wave.open(str(path), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                writer.writeframes(raw[32:64])
            compare_pcm(path, 16000, raw, .001, .001)
            with self.assertRaisesRegex(ValueError, "PCM differs"):
                compare_pcm(path, 16000, raw, 17 / 16000, .001)
            with self.assertRaisesRegex(ValueError, "WAV header"):
                compare_pcm(path, 8000, raw, .002, .002)
            with self.assertRaisesRegex(ValueError, "Invalid reference"):
                compare_pcm(path, 16000, raw, .003, .001)
