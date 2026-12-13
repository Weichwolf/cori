#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify reference metadata and optionally a locally rebuilt voice."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.archive.book_cases import audit_bank
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import read_voice


def check(directory,complete):
    expected = json.loads((ROOT/"experiments/archive/reference/hashes.json").read_bytes())
    data = read_voice(directory)
    files = {unit["file"] for unit in data["units"]}
    if len(files)!=2880 or any(unit["track"] in RESERVED for unit in data["units"]):
        raise ValueError("Wrong region count or reserved track")
    metadata = {'bank.json',"prosody.json","phrase-model.json"}
    if set(expected)!=metadata|files|{"stress.dict","pronunciation.dict"}:
        raise ValueError("Incomplete reference checksums")
    differences = []
    for name in sorted(expected if complete else metadata):
        path = directory/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected[name]:
            differences.append(name)
    if differences:
        raise ValueError(f"{len(differences)} mismatched files, first ten {differences[:10]}")
    if complete:
        print(audit_bank(directory,data,RESERVED))
    else:
        print("Reference metadata verified. Pass --bank to verify local PCM and dictionaries.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",type=Path)
    args = parser.parse_args()
    check(args.bank or ROOT/"experiments/archive/reference",args.bank is not None)
