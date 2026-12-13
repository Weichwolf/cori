#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Launch the Cori inference client."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys

if __name__ == "__main__" and find_spec("torch") is None:
    env = Path(__file__).resolve().parent/".venv"
    python = env/"bin/python"
    if python.is_file() and Path(sys.prefix) != env:
        os.execv(python, [str(python), *sys.argv])
    sys.exit("Install PyTorch in the project virtual environment. See the README.")

from inference import cli

if __name__ == "__main__":
    cli.main()
else:
    sys.modules[__name__] = cli
