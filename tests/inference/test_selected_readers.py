# SPDX-License-Identifier: GPL-3.0-only
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from inference.cli import parse_args
from inference.readers import DEFAULT, HIFI, SELECTED
from training.export.rebuild_readers import verify


class SelectedReadersTest(unittest.TestCase):
    def test_explicit_backend_and_decoder(self):
        for option in (["--coreml", "models"], ["--backend", "cpu"], ["--bundle", "release"],
                       ["--vocoder", "hifi"]):
            self.assertEqual(parse_args(["Hello.", *option])[1].engine, HIFI)
        self.assertEqual(parse_args(["--stream", "--models", "models"])[1].engine, DEFAULT)

    def test_verify_before_install(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            destination = folder/"installed"
            digests = {}
            for name in SELECTED:
                (folder/f"{name}.pt").write_bytes(name.encode())
                digests[name] = hashlib.sha256(name.encode()).hexdigest()
            with patch("training.export.rebuild_readers.SELECTED", digests):
                verify(folder, destination)
                for name in SELECTED:
                    self.assertEqual((destination/f"{name}.pt").read_bytes(), name.encode())
                (folder/f"{HIFI}.pt").write_bytes(b"damaged")
                with self.assertRaises(ValueError):
                    verify(folder, folder/"partial")
                self.assertFalse((folder/"partial").exists())
