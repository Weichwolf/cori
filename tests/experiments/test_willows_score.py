# SPDX-License-Identifier: GPL-3.0-only
"""Check reference location across two archive tracks for one chapter."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.evaluation import willows_score


class ReferenceTracksTest(unittest.TestCase):
    def test_locates_frozen_paragraph_in_the_other_reserved_part(self):
        first = "the quiet station opened before sunrise and welcomed several cyclists"
        second = "a broad river wound past low hills towards the harbour"
        chapter = f"{first}\n\n{second}"
        sections = [f"Section {n}" for n in range(1, 16)]
        sections[8] = sections[10] = sections[11] = chapter
        data = {"512-000": (512, 0, first, first.split()),
                "512-001": (512, 1, second, second.split())}

        def transcribe(_model, tasks):
            self.assertEqual([row["track"] for row, *_ in tasks], [511, 512])
            for (row, _, _, work, _), text in zip(tasks, (first, second), strict=True):
                heard = [dict(word=word, start=i/10, end=(i+1)/10) for i, word in enumerate(text.split())]
                (work/"isolated-words"/f'{row["track"]}.json').write_text(json.dumps(heard))

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source/"book.txt").touch()
            (source/"corpus.json").write_text(json.dumps(dict(
                project="10425", archive="secretagent_1607_librivox", reader="92",
                tracks=[dict(track=n, name=f"{n}.mp3", role="development") for n in (11, 12)])))
            work = source/"evaluation"
            with (
                patch.multiple(willows_score, edition_sections=lambda *_: sections, valid=lambda *_: True,
                               whisper_words=transcribe),
                patch.object(willows_score, "decode", return_value=bytes(2*willows_score.RATE*3)),
                patch.object(willows_score, "extend", return_value="dictionary"),
                patch.object(willows_score.subprocess, "run"),
            ):
                clips, _ = willows_score.references(source, data, work, Path("unused"), "secret-agent")

            ranges = json.loads((work/"reference-ranges.json").read_text())
            self.assertEqual(ranges["512-000"], dict(track=511, start=0, labels=first.split()))
            self.assertEqual(ranges["512-001"], dict(track=512, start=0, labels=second.split()))
            self.assertEqual((clips/"512-000.lab").read_text(), first+"\n")
            self.assertTrue((clips/"512-001.wav").is_file())
