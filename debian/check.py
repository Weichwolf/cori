# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the staged executable with the system Python and no workspace imports."""

from pathlib import Path
import subprocess
import sys
import tempfile
import wave

command = Path(sys.argv[1]).resolve()
text = "“Will you stay?” she asked. I opened the window."
with tempfile.TemporaryDirectory(dir=".") as temp:
    folder = Path(temp).resolve()
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(folder)}
    subprocess.run([command, "--version"], check=True, cwd=folder, env=env)
    subprocess.run([command, text, "-o", "out.wav"], check=True, cwd=folder, env=env)
    with wave.open(str(folder/"out.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (22050, 1, 2)
        assert wav.getnframes() > 22050
        data = wav.readframes(wav.getnframes())
        assert any(data)
    stream = subprocess.run([command, "-o", "-"], input=text.encode(), stdout=subprocess.PIPE,
                            check=True, cwd=folder, env=env)
    assert stream.stdout == data
