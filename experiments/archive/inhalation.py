# SPDX-License-Identifier: GPL-3.0-only
"""Store recorded inhalations as ordinary tuned one-shots and schedule them in rests."""

from experiments.archive.bank import RATE, sample_address, sample_bytes
from inference.frontend.text import SILENCE


def prepare(audio, track, first, last, index, gain_db=0):
    import numpy as np
    from scipy.signal import resample_poly
    from experiments.archive.build_bank import valid_cut, zero_crossings
    from experiments.archive.phone_envelope import RESERVED

    if track in RESERVED or not 0<=first<last<=len(audio):
        raise ValueError("Expected an inventory recording and valid cut boundaries")
    rate = RATE//2
    x = resample_poly(np.asarray(audio[first:last],float),1,2)
    width = round(.020*rate)
    if len(x)<3*width:
        raise ValueError("Expected at least 60 ms for an inhalation")
    x -= x.mean()
    ramp = np.sin(np.linspace(0,np.pi/2,width))**2
    x[:width] *= ramp
    x[-width:] *= ramp[::-1]
    y = np.rint(x*10**(gain_db/20)).clip(-32767,32767).astype("<i2")
    starts = zero_crossings(y,0,width,0,True)
    ends = zero_crossings(y,len(y)-width,len(y)-2,len(y)-1,False)
    if not starts or not ends:
        raise ValueError("Missing inhalation crossings")
    pcm = y[starts[0]:ends[0]+1].copy()
    pcm[0] = pcm[-1] = 0
    if not valid_cut(pcm):
        raise ValueError("Bad inhalation cut")
    selector,key,velocity = sample_address(index)
    frames = 2*len(pcm)
    unit = dict(phones=[SILENCE,SILENCE],file=f"units/{index:04}.wav",frames=frames,
                start=0,stop=frames,track=track,source_start=first,source_stop=last,
                storage_rate=rate,storage_bytes=sample_bytes(len(pcm)),inhale=True,
                pitch_start=0,pitch_end=0,selector=selector,key=key,velocity=velocity)
    return unit,pcm


PROFILE_MARGIN = round(.012*RATE)


def minimum_rest(units):
    """Reserve room for the shortest complete profiled inhalation."""
    return 2*PROFILE_MARGIN+min(unit["frames"] for unit in units)


def schedule(units, first, last, mark, word_count, *, profile=None):
    """Keep the whole breath clear of adjacent note releases and attacks."""
    if not profile and mark=="," and word_count<5:
        return None
    margin = PROFILE_MARGIN if profile else round(.040*RATE)
    available = last-first-2*margin
    fitting = [u for u in units if u["frames"]<=available]
    if not fitting:
        return None
    unit = max(fitting,key=lambda u:u["frames"])
    position = .05 if profile else .65
    at = first+margin+round(position*(available-unit["frames"]))
    event = dict(at=at,file=unit["file"],frames=unit["frames"],centre=0,stop=unit["frames"],
                pitch_start=0,pitch_end=0,key=unit["key"],velocity=unit["velocity"],
                phones=unit["phones"],fallback=False,selector=unit["selector"],
                pitch_targets=[0.,0.],inhale=True)

    if profile:
        # Inventory medians relative to the speech level of each clip.
        category = "stop" if mark == "." else "other"
        if mark == ",":
            category = "long_comma" if word_count >= 8 else "comma"
        gain = profile[category] - profile["levels"][unit["file"]]
        if not -36 <= gain <= 0:
            raise ValueError("Expected pause attenuation between -36 and 0 dB")
        event["air_db"] = gain
    return event


def shape_air(score, frame):
    """Apply CC2 during isolated one-shots and restore the previous curve."""
    from experiments.archive.bank import CHANNEL
    from experiments.archive.breath import NEUTRAL

    command = 0xb0 | CHANNEL
    for event in score["events"]:
        if not event.get("air_db"):
            continue
        first = frame(event["at"])
        last = frame(event["at"]+event["frames"])
        gain = 10**(event["air_db"]/20)
        value = NEUTRAL
        kept = []
        for t, msg in score["messages"]:
            if msg[0] == command and msg[1] == 2 and t <= last:
                value = msg[2]
                if t >= first:
                    continue
            kept.append((t, msg))
        kept.extend([(first, [command, 2, max(1, round(NEUTRAL*gain))]),
                     (last, [command, 2, value])])
        score["messages"] = sorted(kept, key=lambda item:item[0])
