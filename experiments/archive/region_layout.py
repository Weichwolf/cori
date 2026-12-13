#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Allocate MIDI notes to allow recorded transitions to overlap at shared phones."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.archive.bank import FIRST_KEY, KEY_COUNT, RATE, sample_address, write_sample
from experiments.archive.intonation import header_pitch


def allocate(units, detune=64):
    """Permute regions within each velocity layer, preserving the address space."""
    if not units:
        raise ValueError("Expected a nonempty sample bank")
    invalid = {}
    for rate in {u.get("storage_rate",RATE) for u in units}:
        invalid[rate] = []
        for column in range(KEY_COUNT):
            try:
                header_pitch(FIRST_KEY+column,rate,detune)
            except ValueError:
                invalid[rate].append(column)
    phones = sorted({p for u in units for p in u["phones"]})
    edges = np.array([(phones.index(u["phones"][0]),phones.index(u["phones"][-1])) for u in units])
    slots = np.arange(len(units))
    columns = slots%KEY_COUNT
    starts = np.zeros((len(phones),KEY_COUNT),dtype=int)
    ends = np.zeros_like(starts)
    np.add.at(starts,(edges[:,0],columns),1)
    np.add.at(ends,(edges[:,1],columns),1)
    # A region such as a sustained vowel cannot collide with itself here.
    self_edges = int(np.count_nonzero(edges[:,0]==edges[:,1]))
    conflicts = [int((starts*ends).sum())-self_edges]
    while conflicts[-1]:
        for first in range(0,len(units),KEY_COUNT):
            group = slots[first:first+KEY_COUNT]
            keys = np.arange(len(group))
            a,b = edges[group].T
            starts[a,keys] -= 1
            ends[b,keys] -= 1
            cost = ends[a,:len(group)]+starts[b,:len(group)]
            # Keep the original assignment on ties, and reject unencodable headers.
            cost = (cost*(KEY_COUNT+1)+(keys[:,None]!=keys)).astype(float)
            for i,source in enumerate(group):
                for k in invalid[units[source].get("storage_rate",RATE)]:
                    if k < len(group):
                        cost[i,k] = np.inf
            rows,assignment = linear_sum_assignment(cost)
            group[assignment] = group[rows]
            starts[a,assignment] += 1
            ends[b,assignment] += 1
        count = int((starts*ends).sum())-self_edges
        conflicts.append(count)
        if count >= conflicts[-2]:
            break
    return slots,conflicts


def main():
    from experiments.archive.book_cases import audit_bank
    from experiments.archive.phone_envelope import RESERVED
    from experiments.archive.speech import read_voice, pcm_file
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    src,dest = args.source,args.output
    data = read_voice(src)
    before = audit_bank(src,data,RESERVED)
    if data.get("intonation_zones"):
        parser.error("Expected one MIDI address per region")
    bank = json.loads((src/'bank.json').read_bytes())
    units = bank["units"]
    slots,counts = allocate(units,bank.get("osc_detune",64))
    print("Conflicting region pairs:",counts,flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"units").mkdir()
    for f in ("pronunciation.dict","prosody.json","prosody-midi.npz","phrase-model.json"):
        if (src/f).is_file():
            shutil.copyfile(src/f,dest/f)
    bank["units"] = []
    for index,source in enumerate(slots):
        selector,key,velocity = sample_address(index)
        u = units[source]
        rate = u.get("storage_rate",RATE)
        pcm = pcm_file(src,u["file"],raw=True,expected_rate=rate)
        write_sample(dest/u["file"],pcm.tobytes(),key,rate)
        bank["units"].append(dict(u,key=key,selector=selector,velocity=velocity))
    if data.get("phrase_model",{}).get("phone_boundaries"):
        from experiments.archive.phone_timing import encode
        positions = {u["file"]:u["fractions"] for u in data["units"] if "fractions" in u}
        model = data["phrase_model"]
        model["phone_boundaries"] = encode(bank["units"],positions)
        (dest/"phrase-model.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
    (dest/'bank.json').write_text(json.dumps(bank,ensure_ascii=False,separators=(",",":")))
    after = audit_bank(dest,read_voice(dest),RESERVED)
    if after["sample_page_bytes"] != before["sample_page_bytes"]:
        raise ValueError("Region allocation changed PCM storage")
    print(after)


if __name__ == "__main__":
    main()
