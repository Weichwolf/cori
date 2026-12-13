# SPDX-License-Identifier: GPL-3.0-only
"""Find compatible vowel cycles and model the amplifier after Note Off."""

from functools import lru_cache
import math

import numpy as np

from experiments.archive.bank import RATE

FIRST_PAGE = 228
PAGE = 264
RELEASE = 22
# Lead the target join by the half-amplitude point of the release.
LEAD = round(.0026*RATE)


def loop_fields(start, end, frames):
    """Return relative header fields 11..13 in source-sample units."""
    if not FIRST_PAGE <= start < end <= frames:
        raise ValueError("Loop outside refill pages")
    restart,skip = divmod(start-FIRST_PAGE,PAGE)
    last,tail = divmod(end-FIRST_PAGE,PAGE)
    if restart >= last or not tail:
        raise ValueError("Loop must use separate restart and partial end pages")
    return (skip<<15) | 512 | tail, restart+1, last+1


def choose(samples, unit):
    """Match two rising crossings in the steady portion before the stored fade."""
    x = np.asarray(samples,dtype=float)
    half = round(.003*RATE)
    begin = max(FIRST_PAGE,unit["start"]+half,unit["stop"]-round(.048*RATE))
    end = unit["stop"]-round(.008*RATE)
    if end-begin < .009*RATE:
        return None
    crossings = np.flatnonzero((x[:-1]<=0)&(x[1:]>0))+1
    candidates = crossings[(crossings>=begin)&(crossings<=end)]
    best, pair = .86,None
    for b in candidates:
        if (b-FIRST_PAGE)%PAGE == 0:
            continue
        y = x[b-half:b+half]
        power = y@y
        if power < len(y)*450**2:
            continue
        for a in candidates:
            if not .009*RATE <= b-a <= .033*RATE:
                continue
            z = x[a-half:a+half]
            score = 2*(y@z)/(power+z@z)-.04*(end-b)/(.02*RATE)
            if score > best:
                best,pair = score,[int(a),int(b)]
    if pair:
        loop_fields(*pair,len(x))
    return pair


def extend(samples, loop, length):
    a,b = loop
    loop_fields(a,b,len(samples))
    if length <= b:
        return np.asarray(samples)[:length]
    return np.concatenate((samples[:b],np.resize(samples[a:b],length-b)))


@lru_cache(maxsize=8)
def release(control=RELEASE):
    """Use the firmware's 16-frame decay law, with a linear control ramp."""
    if not 1 <= control <= 50:
        raise ValueError("Expected a short speech release")
    full = 1<<23
    step = full*16/(RATE*.0005*10**(control/25))
    coefficient = math.floor(step-step**2/(4*full))
    levels = [full-1]
    while levels[-1]:
        levels.append(levels[-1]*(full-coefficient)//full)
    return np.interp(np.arange(16*(len(levels)-1)),16*np.arange(len(levels)),levels)/full


def main():
    import argparse
    import json
    from pathlib import Path
    import shutil

    from inference.frontend.text import VOWELS
    from experiments.archive.book_cases import audit_bank
    from experiments.archive.phone_envelope import RESERVED
    from experiments.archive.speech import pcm_file, read_voice

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--transitions",action="store_true")
    parser.add_argument("--duration-scale",type=float,default=1.1)
    args = parser.parse_args()
    src,dest = args.source,args.output
    if not .8 <= args.duration_scale <= 1.4:
        parser.error("Expected duration scale in [0.8,1.4]")
    data = read_voice(src)
    audit_bank(src,data,RESERVED)
    bank = json.loads((src/'bank.json').read_bytes())
    if bank.get("bend_range")!=2 or any("loop" in u for u in bank["units"]):
        parser.error("Expected a tuned one-shot bank")
    model = data["phrase_model"]
    model.update(sustain_transitions=args.transitions,duration_scale=args.duration_scale)
    for u in bank["units"]:
        if "storage_rate" in u:
            continue
        if not u.get("nucleus") and not (args.transitions and u["pitch_end"]
                                         and u["phones"][-1][0] in VOWELS):
            continue
        pair = choose(pcm_file(src,u["file"]),u)
        if pair:
            u["loop"] = pair
    dest.mkdir(parents=True,exist_ok=False)
    shutil.copytree(src/"units",dest/"units")
    for name in ("pronunciation.dict","prosody.json","prosody-midi.npz"):
        if (src/name).is_file():
            shutil.copyfile(src/name,dest/name)
    for name,obj in [('bank.json',bank),("phrase-model.json",model)]:
        (dest/name).write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
    print(sum("loop" in u for u in bank["units"]),"looped samples")
    print(audit_bank(dest,read_voice(dest),RESERVED))


if __name__ == "__main__":
    main()
