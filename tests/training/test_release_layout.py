# SPDX-License-Identifier: GPL-3.0-only
"""Check the standalone release layout without large model files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.export.package_complete_coreml import NOTICES, stage


class ReleaseLayout(unittest.TestCase):
    def test_stages_inference_package_and_bundle(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root/"bundle"
            bundle.mkdir()
            (bundle/"bundle.json").write_text("{}\n")
            notices = root/"notices"
            notices.mkdir()
            for name in NOTICES:
                (notices/name).write_text(name)
            release = root/"release"
            stage(bundle, notices, release)

            self.assertTrue((release/"cori.py").is_file())
            self.assertTrue((release/"inference/cli.py").is_file())
            self.assertTrue((release/"inference/backends/reading_bundle.py").is_file())
            self.assertTrue((release/"inference/benchmark_coreml.py").is_file())
            self.assertEqual((release/"local/coreml/bundle.json").read_text(), "{}\n")
            self.assertEqual({p.name for p in (release/"licenses").iterdir()}, set(NOTICES))
            self.assertFalse((release/"training").exists())
            self.assertFalse((release/"experiments").exists())
