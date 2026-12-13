#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Stage the standalone CLI, complete models and third-party notices."""

import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ("Apache-2.0.txt", "CC-BY-4.0.txt", "CMUdict.txt")


def stage(bundle, notices, output):
    if not (bundle/"bundle.json").is_file():
        raise ValueError("Expected a complete exported model bundle")
    for name in NOTICES:
        if not (notices/name).is_file():
            raise ValueError(f"Missing upstream license {name}")
    output.mkdir()
    shutil.copytree(bundle, output/"local/coreml")
    for name in ("cori.py", "LICENSE", "requirements.txt"):
        shutil.copyfile(ROOT/name, output/name)
    shutil.copyfile(ROOT/"docs/coreml-complete.md", output/"README.md")
    speech = output/"sounds/speech"
    speech.mkdir(parents=True)
    for path in (ROOT/"sounds/speech").glob("*.py"):
        if not path.name.startswith("test_"):
            shutil.copyfile(path, speech/path.name)
    (output/"tools").mkdir()
    shutil.copyfile(ROOT/"tools/benchmark_coreml.py", output/"tools/benchmark_coreml.py")
    (output/"licenses").mkdir()
    for name in NOTICES:
        shutil.copyfile(notices/name, output/"licenses"/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("notices", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.bundle, args.notices, args.output)
