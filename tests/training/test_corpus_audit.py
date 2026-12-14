# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks for the four frozen evaluation splits."""

from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from training.corpus.corpus import BOOKS, NAMES, ROOT, check_inventory_lock, check_split, partition_clips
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

    def test_vits_cuts_join_adjacent_clauses_without_crossing_alignment_holes(self):
        from training.corpus.vits_data import utterances

        prefix = [0, 80, 0, 8, ["she", "left"], ",", ""]
        broken = [100, 190, 9, 16, ["he", "waited"], ".", ","]
        parts = [[190, 270, 16, 23, ["after", "a", "while"], ",", "."],
                 [270, 410, 23, 31, ["she", "returned"], "!", ","]]
        trailing = [410, 450, 31, 34, ["later"], ",", "!"]
        self.assertEqual(list(utterances([prefix, broken, *parts, trailing])), [[broken], parts])

    @unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
    def test_vits_inventory_comparison_keeps_validation_chapters_out_of_both_arms(self):
        from experiments.neural.vits_inventory_scale import BOOKS as VITS_BOOKS, RATE, load_plan, split

        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio"
            audio.mkdir()
            rows = []
            for book in VITS_BOOKS:
                for number in (1, 2, 4, 7):
                    track = 100*book+number
                    clip = f"{track:02}-0000"
                    key = clip+"-0000"
                    path = audio/f"{key}.wav"
                    with wave.open(str(path), "wb") as writer:
                        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                        writer.writeframes(bytes(32))
                    rows.append(dict(id=key, clip=clip, track=track, samples=16,
                                     sha256=sha256(path.read_bytes()).hexdigest(), text="It is quiet."))
            inventory = root/"inventory.json"
            inventory.write_text(json.dumps(dict(sample_rate=RATE, train=rows)))
            (root/"train.csv").write_text("".join(f"{row['id']}.wav|{row['text']}\n" for row in rows))
            plan = root/"split.json"
            with redirect_stdout(StringIO()):
                split(root, plan)
            verified, _ = load_plan(root, plan)
            groups = verified["groups"]
            self.assertLess(set(groups["quarter"]), set(groups["full"]))
            fitting_tracks = {rows[i]["track"] for i in groups["full"]}
            held_tracks = {rows[i]["track"] for i in groups["validation"]}
            self.assertTrue(held_tracks.isdisjoint(fitting_tracks))
            self.assertEqual(len(held_tracks), 2*len(VITS_BOOKS))
            groups["full"].append(groups["validation"][0])
            plan.write_text(json.dumps(verified))
            with self.assertRaisesRegex(ValueError, "separate validation chapters"):
                load_plan(root, plan)
            rows[0]["track"] = 5
            inventory.write_text(json.dumps(dict(sample_rate=RATE, train=rows)))
            with self.assertRaisesRegex(ValueError, "Expected inventory audio only|Unexpected inventory entry"):
                split(root, root/"invalid.json")

    def test_changed_transcript(self):
        self.rows[0]["text"] += " extra"
        with self.assertRaisesRegex(ValueError, "frozen passage"):
            check_split("guide-to-men", self.rows, self.protocol, self.aligned)

    def test_reviewed_protocol_hashes(self):
        reports = json.loads((ROOT / "experiments/protocols/isolated-inventory.json").read_bytes())
        self.assertEqual(set(reports), set(NAMES))
        current = {}
        for book, report in reports.items():
            with self.subTest(book=book):
                path = ROOT / "experiments/protocols" / f"{book}.json"
                current[book] = dict(report, protocol_sha256=sha256(path.read_bytes()).hexdigest())
        check_inventory_lock(current, reports)
        for book in current:
            for field in ("protocol_sha256", "manifest_sha256"):
                with self.subTest(changed=book, field=field):
                    changed = current.copy()
                    changed[book] = dict(current[book], **{field: "changed"})
                    with self.assertRaisesRegex(ValueError, book):
                        check_inventory_lock(changed, reports)

    def test_foreign_chapter_rejected_before_alignment(self):
        row = {"track": 201, "role": "inventory", "id": "201-0000"}
        with self.assertRaisesRegex(ValueError, "does not belong"):
            partition_clips("guide-to-men", [row])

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
