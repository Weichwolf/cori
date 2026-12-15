# SPDX-License-Identifier: GPL-3.0-only
"""Stage only English CPU inference files from the pinned local runtime."""

from hashlib import sha256
from pathlib import Path
import shutil
import sys

root = Path("debian/tmp/usr")
deps = Path("local/vits-piper/deps")
runtime = root/"lib/cori"
assets = root/"share/cori"
docs = root/"share/doc/cori"


def copy(source, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, dest)


for suffix, digest in [
    ("", "c0a26190cfd314f2cc0da59f5f25856eaea30a2dd9250404e06aad64b96c50b9"),
    (".json", "99981d51c681eb6dd02d92721ce4b29051725dca0ce3efe00fcd8900501893c6"),
]:
    model = Path("local/vits-long/onnx/epoch-36.onnx"+suffix)
    if sha256(model.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected voice file {model}")
    copy(model, assets/("voice.onnx"+suffix))

command = root/"bin/cori"
command.parent.mkdir(parents=True, exist_ok=True)
command.write_text(Path("inference/cori").read_text().replace("@VERSION@", sys.argv[1]))
command.chmod(0o755)
for module in ("__init__", "audio_format", "frontend/__init__", "frontend/text", "frontend/lexicon",
               "playback/__init__", "playback/reading_stream"):
    path = Path("inference")/(module+".py")
    copy(path, runtime/path)

for package, files in {
    "piper_tts": [
        "__init__.py", "voice.py", "config.py", "const.py", "phoneme_ids.py", "phonemize_espeak.py",
        "tashkeel/__init__.py", "espeakbridge.so", "espeak-ng-data/en_dict", "espeak-ng-data/phontab",
        "espeak-ng-data/phonindex", "espeak-ng-data/phondata", "espeak-ng-data/intonations",
        "espeak-ng-data/lang/gmw/en", "espeak-ng-data/lang/gmw/en-GB-x-rp",
    ],
    "onnxruntime": [
        "__init__.py", "capi/__init__.py", "capi/_ld_preload.py", "capi/_pybind_state.py",
        "capi/build_and_package_info.py", "capi/onnxruntime_inference_collection.py",
        "capi/onnxruntime_validation.py", "capi/libonnxruntime_providers_shared.so",
        "capi/onnxruntime_pybind11_state.cpython-313-x86_64-linux-gnu.so",
    ],
}.items():
    for name in files:
        copy(deps/package/name, runtime/package/name)
for name in ("piper_tts-1.9.0", "onnxruntime-1.24.2"):
    if not (deps/(name+".dist-info")/"METADATA").is_file():
        raise ValueError(f"Missing pinned runtime {name}")
copy(deps/"onnxruntime/LICENSE", docs/"ONNXRuntime-LICENSE")
copy(deps/"onnxruntime/ThirdPartyNotices.txt", docs/"ThirdPartyNotices.txt")
