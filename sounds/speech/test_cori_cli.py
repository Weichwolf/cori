# SPDX-License-Identifier: GPL-3.0-only
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import unittest

from cori import parse_args


class CoriCliTest(unittest.TestCase):
    def test_default(self):
        for text in ("Good morning.", "pulse"):
            _, args = parse_args([text])
            self.assertEqual((args.engine, args.text), ("neural", text))

    def test_wav(self):
        _, args = parse_args(["Hello.", "-o", "sample.wav"])
        self.assertEqual((args.engine, args.output), ("neural", Path("sample.wav")))

    def test_explicit(self):
        for engine in ("neural", "pulse", "attention"):
            _, args = parse_args([engine, "Hello."])
            self.assertEqual((args.engine, args.text), (engine, "Hello."))

    def test_stdin(self):
        for argv, engine in ((["--stream"], "neural"), (["attention", "--stream"], "attention")):
            _, args = parse_args(argv)
            self.assertEqual((args.engine, args.text, args.stream), (engine, None, True))

    def test_optional_vocoder(self):
        for argv in (["Hello."], ["--stream"]):
            _, args = parse_args([*argv, "--vocoder", "vocos"])
            self.assertEqual((args.engine, args.vocoder), ("neural", "vocos"))

    def test_invalid(self):
        for argv in ([], ["missing", "Hi."], ["pulse", "--stream"], ["Hello.", "--stream"],
                     ["Hello.", "--controls", "controls.npz"], ["pulse", "Hi.", "--vocoder", "vocos"]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)
