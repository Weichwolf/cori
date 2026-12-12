#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a bounded, phase-checked voice bank from MFA phone TextGrids."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import re
from statistics import median
import wave

import numpy as np
from scipy.signal import correlate
from scipy.io import wavfile

from bank import (CATALOG_COUNT, CLAUSE_EDGE_SECONDS, PAGE_BYTES, PAGES_PER_CATALOGUE_ALIGNMENT,
                  KEY_COUNT, RATE, SILENCE, SL_LIMIT, V1_LIMIT, VOWELS,
                  fade_half_width, join_weight, phone, sample_address, sample_bytes, write_sample)
from corpus_split import EXCLUDED, TRACK_OFFSETS
from fetch_corpus import BOOKS
from spectral_targets import PhoneSpectra
from intonation import SEMITONE_OFFSETS
from phonation import blend_sources

TIER = re.compile(r"^\s*item \[\d+\]:", re.MULTILINE)
INTERVAL = re.compile(r'xmin\s*=\s*([-0-9.eE]+)\s+xmax\s*=\s*([-0-9.eE]+)\s+text\s*=\s*"([^"]*)"')
SEARCH = round(.013 * RATE)
BANK_RESERVE = CATALOG_COUNT * PAGES_PER_CATALOGUE_ALIGNMENT * PAGE_BYTES
MAX_CANDIDATES = 10
TEMPO_BANDS = (0.70, 1.00, 1.42)
TYPICAL_TRANSITION_MS = 74
MIN_OVERLAP = round(.003 * RATE)
MAX_VOWEL_PITCH = 390
MIN_VOWEL_PITCH = 85


@dataclass(slots=True, frozen=True)
class Candidate:
    labels: tuple
    track: int
    start: int
    stop: int
    margin_start: int
    margin_stop: int
    score: float
    anchors: tuple = ()


def read_tier(path, name):
    text = path.read_text(encoding="utf-8-sig")
    for tier in TIER.split(text):
        label = re.search(r'name\s*=\s*"([^"]*)"', tier)
        if label and label.group(1).endswith(name):
            return [(max(0.0, float(start)), max(0.0, float(end)), value)
                    for start, end, value in INTERVAL.findall(tier)]
    raise ValueError(f"Missing {name!r} tier in {path}")


def cache_candidate(entries, candidate):
    transitions = len(candidate.labels) - 1
    milliseconds = (candidate.stop - candidate.start) * 1000 / RATE / transitions
    band = min(range(len(TEMPO_BANDS)), key=lambda index:
               abs(math.log(milliseconds / (TYPICAL_TRANSITION_MS * TEMPO_BANDS[index]))))
    group = entries[candidate.labels][band]
    if any((entry.track, entry.start, entry.stop) ==
           (candidate.track, candidate.start, candidate.stop) for entry in group):
        return
    group.append(candidate)
    if len(group) > MAX_CANDIDATES:
        target = TYPICAL_TRANSITION_MS * TEMPO_BANDS[band] * RATE * transitions / 1000
        group.sort(key=lambda item: item.score + .25 * abs(math.log((item.stop-item.start)/target)))
        del group[MAX_CANDIDATES:]


def gather(collection, grids, spectra):
    entries = defaultdict(lambda: [[] for _ in TEMPO_BANDS])
    occurrences = Counter()
    total_phones = Counter()
    phone_lengths = defaultdict(Counter)
    pronunciations = defaultdict(Counter)
    context_pronunciations = defaultdict(lambda: defaultdict(Counter))
    exact = set()
    positions = defaultdict(list)
    scores = []
    for grid in sorted(grids.rglob("*.TextGrid")):
        clip = collection[grid.stem]
        if clip["role"] != "inventory":
            continue
        track = clip["track"]
        origin = round(RATE * clip["offset_seconds"])
        phones = [(origin + round(start * RATE), origin + round(stop * RATE), phone(label))
                  for start, stop, label in read_tier(grid, "phones")]
        evidence = (1 - clip["anchor_coverage"]) * 2.5
        centres = [(start + stop) // 2 for start, stop, _ in phones]
        spectra.observe(track,centres,[label for _,_,label in phones])
        windows = set()

        def note_context(i, j, is_word_context=False):
            labels = tuple(item[2] for item in phones[i:j+1])
            if None in labels or all(label == SILENCE for label in labels):
                return
            if SILENCE in labels[1:-1]:
                return
            left, right = phones[i], phones[j]
            edge = round(CLAUSE_EDGE_SECONDS*RATE)
            start = centres[i] if left[2] != SILENCE else max(left[0], left[1]-edge)
            stop = centres[j] if right[2] != SILENCE else min(right[1], right[0]+edge)
            length = (stop-start)/RATE
            transitions = len(labels)-1
            if not .024 <= length <= min(1.25, .20 + .102 * transitions):
                return
            score = evidence
            if right[2] == SILENCE and right[1]-right[0] >= round(.08*RATE):
                # Prefer a natural release into a pause over a cut inside a word.
                score -= .9
            anchors = tuple(centre-start for centre in centres[i+1:j])
            candidate = Candidate(labels,track,start,stop,max(left[0],start-SEARCH),
                                  min(right[1],stop+SEARCH),score,anchors)
            cache_candidate(entries,candidate)
            if not is_word_context:
                occurrences[labels] += 1
                if len(labels) == 2:
                    exact.add(labels)
            if len(labels) >= 3 and (i,j) not in windows:
                windows.add((i,j))
                positions[labels].append(len(scores)+i)

        for i,(start,stop,label) in enumerate(phones):
            if label is not None:
                total_phones[label] += 1
            if label and label != SILENCE:
                phone_lengths[label][round((stop-start)/RATE*1000)] += 1
                mid = centres[i]
                # Half phones are available if there is no recorded transition.
                for labels,left,right in (((SILENCE,label),start,mid),((label,SILENCE),mid,stop)):
                    length = (right-left)/RATE
                    if .016 <= length <= .24:
                        score = evidence+.45
                        cache_candidate(entries,Candidate(labels,track,left,right,
                                                          start-SEARCH,stop+SEARCH,score))
            for width in (2,3,4,5):
                j = i+width-1
                if j >= len(phones) or width > 2 and phones[j-1][2] == SILENCE:
                    break
                note_context(i,j)

        words = []
        for left,right,word in read_tier(grid,"words"):
            if not word or word.startswith("<"):
                continue
            first = bisect_left(centres,origin+round(left*RATE))
            last = bisect_left(centres,origin+round(right*RATE))-1
            if not 0 <= first <= last < len(phones):
                continue
            labels = tuple(item[2] for item in phones[first:last+1])
            if None in labels or SILENCE in labels:
                continue
            pronunciations[word][labels] += 1
            words.append((first,last,word,labels))
        for index,(first,last,word,labels) in enumerate(words):
            following = words[index+1][0] if index+1<len(words) else None
            context = "end"
            if following is not None and phones[following][0]-phones[last][1]<.15*RATE:
                context = "vowel" if phones[following][2][0] in VOWELS else "consonant"
            context_pronunciations[word][context][labels] += 1
            for _,end,_,_ in words[index:index+3]:
                if 3 <= end-first+1 <= 18:
                    note_context(first,end,True)
            # Common cross-word transitions preserve the reduction and rhythm
            # of neighbouring words.
            for anchor, end in ((first-1, last), (first, last+1), (first-1, last+1)):
                if 0 <= anchor < end < len(phones) and 3 <= end-anchor+1 <= 18:
                    note_context(anchor,end,True)
        scores.extend(join_weight(label) for _,_,label in phones)
    typical = {symbol:round(median(lengths.elements()) * RATE/1000)
               for symbol,lengths in phone_lengths.items()}
    typical[SILENCE] = round(.047*RATE)
    variants = {}
    for word,groups in context_pronunciations.items():
        dominant = pronunciations[word].most_common(1)[0][0]
        for context,counts in groups.items():
            labels,n = counts.most_common(1)[0]
            if labels!=dominant and n>=8 and counts.total()>=16 and n/counts.total()>.48:
                variants.setdefault(word,{})[context] = labels
    return entries,occurrences,total_phones,exact,pronunciations,variants,typical,positions,scores


def zero_crossings(audio, left, right, target, attack):
    left = max(0, left)
    right = min(len(audio)-2, right)
    if right <= left:
        return []
    region = audio[left:right+2]
    if attack:
        offsets = np.flatnonzero((region[:-1] <= 0) & (region[1:] > 0))
    else:
        offsets = np.flatnonzero((region[:-1] > 0) & (region[1:] <= 0)) + 1
    indexes = offsets + left
    return sorted(indexes, key=lambda item: abs(item-target))[:70]


def level_and_pitch(samples, index):
    half = round(.015 * RATE)
    signal = samples[max(0, index-half):min(len(samples), index+half)].astype(float)
    if len(signal) < half:
        return -75.0, 0.0
    signal -= np.mean(signal)
    rms = np.sqrt(np.mean(signal**2))
    normalized = max(rms / 32768, .00001)
    if rms < 45:
        return round(20*np.log10(normalized), 2), 0.0
    corr = correlate(signal, signal, method="fft")[len(signal)-1:]
    low, high = RATE//MAX_VOWEL_PITCH, RATE//MIN_VOWEL_PITCH
    local = np.flatnonzero((corr[low:high] > corr[low-1:high-1])
                           & (corr[low:high] >= corr[low+1:high+1])) + low
    peak = max(corr[local], default=0)
    indices = local[corr[local] > max(.52*corr[0], .90*peak)]
    pitch = RATE / indices[0] if len(indices) else 0.0
    return round(20*np.log10(normalized), 2), round(float(pitch), 2)


def cut(samples, candidate, onset_pitch=0, release_pitch=0, *, separate_excitation=False):
    start, stop = candidate.start, candidate.stop
    onset_width = fade_half_width(candidate.labels[0])
    release_width = fade_half_width(candidate.labels[-1])
    if candidate.labels[-1] == SILENCE:
        release_width = min(round(.012*RATE), (stop-start)//3)
    lefts = zero_crossings(samples, candidate.margin_start, start-MIN_OVERLAP//2,
                           start-onset_width, True)
    ends = zero_crossings(samples, stop+MIN_OVERLAP//2, candidate.margin_stop,
                          stop+release_width, False)
    lefts.sort(key=lambda frame: start-frame<onset_width)
    ends.sort(key=lambda frame: frame-stop<release_width)
    for first in lefts:
        onset = samples[first:start].astype(np.float64)
        if not len(onset):
            continue
        rise_half = min(onset_width,start-first)
        fade_in = crossfade(np.arange(len(onset))-len(onset),rise_half)
        check = np.flatnonzero(np.rint(onset*fade_in))
        if not len(check) or onset[check[0]] < 0:
            continue
        for last in ends[:30]:
            audio = samples[first:last+1].astype(np.float64)
            anchor_left = start-first
            anchor_right = stop-first
            # Around a shared join anchor the outgoing and incoming gains add to one.
            time = np.arange(len(audio))
            rise = crossfade(time-anchor_left,rise_half)
            fall = crossfade(anchor_right-time,min(release_width,last-stop))
            if separate_excitation:
                shaped = blend_sources(samples,first,last,rise,fall,onset_pitch,release_pitch)
                pcm = np.rint(shaped).clip(-32768,32767).astype("<i2")
                if valid_cut(pcm):
                    return pcm, int(anchor_left), int(anchor_right)
            pcm = np.rint(audio*rise*fall).astype("<i2")
            if valid_cut(pcm):
                return pcm, int(anchor_left), int(anchor_right)
    return None


def valid_cut(pcm):
    active = np.flatnonzero(pcm)
    return bool(len(active) and pcm[active[0]]>0 and pcm[active[-1]]>0
                and np.max(np.abs(pcm.astype(np.int32)))>=75)


def crossfade(frames, half_width):
    value = np.clip((frames+half_width)/(2*half_width),0,1)
    return .5-.5*np.cos(np.pi*value)


def load_pcm(decoded, track, cache):
    if track not in cache:
        rate, samples = wavfile.read(decoded / f"{track:02}.wav", mmap=True)
        if rate != RATE or samples.ndim != 1 or samples.dtype != np.int16:
            raise ValueError("Expected mono 16-bit Cori PCM at 44.1 kHz")
        cache[track] = samples
    return cache[track]


def edge_spectrum(audio, index):
    half = round(.014*RATE)
    signal = audio[max(0,index-half):min(len(audio),index+half)].astype(float)
    if len(signal) < half or np.std(signal) < 35:
        return None
    spectrum = np.abs(np.fft.rfft(signal*np.hanning(len(signal)),2048))**2
    bounds = np.rint(np.array((120,320,650,1250,2300,4000,7200))*2048/RATE).astype(int)
    energies = [spectrum[a:b].sum() for a,b in zip(bounds,bounds[1:])]
    db = 10*np.log10(np.maximum(1e-6,energies))
    return np.rint(db-db.mean()).clip(-40,40).astype(int).tolist()


def context_order(entries, positions, scores):
    """Spend memory on joins the stored contexts can still eliminate."""
    weights = np.asarray(scores,dtype=np.float32)
    candidates = {}
    queue = []
    for phones,starts in positions.items():
        if len(starts)<3:
            continue
        size = median(sample_bytes(entry.stop-entry.start) for entry in entries[phones])
        indices = np.asarray(starts)[:,None]+np.arange(1,len(phones)-1)
        factor = 1 / size**.71
        candidates[phones] = indices,factor
        heapq.heappush(queue,(-float(weights[indices].sum())*factor,phones))
    while queue:
        _,phones = heapq.heappop(queue)
        indices,factor = candidates[phones]
        value = -float(weights[indices].sum())*factor
        if value>=0:
            continue
        if queue and value>queue[0][0]:
            heapq.heappush(queue,(value,phones))
            continue
        # The caller marks a context as contributing only after a cut is stored.
        kept = yield phones
        if kept:
            weights[indices] *= .45


def choose(bands, counts, typical, positions, scores, spectra, decoded, output, budget, maximum_samples,
           separate_excitation):
    entries = {labels: [item for group in groups for item in group]
               for labels,groups in bands.items()}
    cache = {}
    features = {}
    chosen = []
    reserved = BANK_RESERVE
    playback_bytes = 300_000
    variations = defaultdict(list)
    rows = 0

    def measure_at(track, frame):
        key = track,frame
        if key not in features:
            audio = load_pcm(decoded,track,cache)
            features[key] = level_and_pitch(audio,frame)
        return features[key]

    def measure(entry):
        return measure_at(entry.track,entry.start),measure_at(entry.track,entry.stop)

    def voiced_edges(entry):
        labels = entry.labels[0], entry.labels[-1]
        return [edge for label, edge in zip(labels, measure(entry), strict=True)
                if join_weight(label) > 1]

    def insert(entry):
        nonlocal playback_bytes, rows
        # Even a cut with no overlap must store the full interval between anchors.
        minimum = sample_bytes(entry.stop-entry.start)
        if len(chosen) >= maximum_samples or rows+reserved+playback_bytes+minimum >= budget:
            return False
        audio = load_pcm(decoded,entry.track,cache)
        (level_left,pitch_left),(level_right,pitch_right) = measure(entry)
        onset = pitch_left if join_weight(entry.labels[0])>1.0 else 0
        release = pitch_right if join_weight(entry.labels[-1])>1.0 else 0
        result = cut(audio,entry,onset,release,separate_excitation=separate_excitation)
        if result is None:
            return False
        pcm, start, stop = result
        storage = sample_bytes(len(pcm))
        if rows+reserved+playback_bytes+storage >= budget:
            return False
        selector, key, velocity = sample_address(len(chosen))
        name = f"{len(chosen):04}.wav"
        unit = {"phones":entry.labels,"file":f"units/{name}","frames":len(pcm),
                "start":start,"stop":stop,"selector":selector,"key":key,"velocity":velocity,
                "track":entry.track,"source_start":entry.start,"source_stop":entry.stop,
                "pitch_start":pitch_left,"pitch_end":pitch_right,
                "level_start":level_left,"level_end":level_right,
                "band_start":edge_spectrum(audio,entry.start),
                "band_end":edge_spectrum(audio,entry.stop),"storage_bytes":storage}
        if entry.anchors:
            unit["anchors"] = entry.anchors
            unit["pitch_anchors"] = [
                round(measure_at(entry.track,entry.start+offset)[1])
                if label[0] in VOWELS else 0
                for label,offset in zip(entry.labels[1:-1],entry.anchors,strict=True)
            ]
        weight = len(json.dumps(unit,ensure_ascii=False,separators=(",",":")).encode())+3
        if rows+reserved+playback_bytes+weight+storage >= budget:
            return False
        write_sample(output/"units"/name,pcm.tobytes(),key)
        chosen.append(unit)
        variations[entry.labels].append(entry)
        rows += storage
        playback_bytes += weight
        return True

    def ordered(labels, tempo=1.0):
        typical_frames = sum(typical[label] for label in labels)
        typical_frames -= (typical[labels[0]] + typical[labels[-1]]) / 2
        target_frames = max(.024*RATE, tempo*typical_frames)

        def score(entry):
            ends = measure(entry)
            observed = [pitch for _,pitch in ends if pitch]
            pitch_error = sum(abs(math.log2(pitch/216)) for pitch in observed)/max(1,len(observed))
            # Weak or unvoiced edges leave little usable overlap at a vowel join.
            for level, pitch in voiced_edges(entry):
                pitch_error += (0 if pitch else 1.4) + max(0, -32-level)/10
            duration_error = abs(math.log((entry.stop-entry.start) / target_frames))
            # A silence label also occurs on half-phone fallbacks. Check the PCM
            # so the compiler can select clean starts and naturally decaying tails.
            edge_error = 0.0
            if labels[-1] == SILENCE:
                level, pitch = ends[-1]
                edge_error += max(0, (level+49)/10) + bool(pitch)
            if labels[0] == SILENCE:
                edge_error += max(0, (ends[0][0]+47)/10)
            return (entry.score + .70*pitch_error + 1.4*(duration_error+edge_error)
                    + .34*spectra.distance(entry))
        return sorted(entries[labels],key=score)

    pairs = sorted((key for key in entries if len(key) == 2),
                   key=lambda key: (SILENCE not in key,-counts[key],key))
    for labels in pairs:
        # Keep room for coherent multi-phone recordings as well as basic coverage.
        if SILENCE not in labels:
            if counts[labels] < 22 or rows+playback_bytes+reserved >= .32*budget:
                continue
        for candidate in ordered(labels):
            if insert(candidate):
                break
    for labels in sorted(variations,key=lambda key: counts[key],reverse=True):
        if counts[labels] < 65 or rows+playback_bytes+reserved >= .43*budget:
            break
        first = variations[labels][0]
        for candidate in ordered(labels,.69):
            if candidate.stop-candidate.start < .83*(first.stop-first.start) and insert(candidate):
                break

    order = context_order(entries,positions,scores)
    kept = None
    while len(chosen)<maximum_samples and rows+playback_bytes+reserved<.90*budget:
        try:
            labels = order.send(kept)
        except StopIteration:
            break
        kept = any(insert(candidate) for candidate in ordered(labels,.88))

    def fallback_rank(entry):
        missing = sum(pitch == 0 for _, pitch in voiced_edges(entry))
        return missing, entry.stop-entry.start, entry.score

    for labels in pairs:
        if len(chosen) >= maximum_samples:
            break
        if variations[labels]:
            continue
        for candidate in sorted(entries[labels], key=fallback_rank):
            if insert(candidate):
                break
    return chosen, rows+reserved


def place_tuned_samples(units, counts, positions, output, limit):
    def priority(unit):
        labels = tuple(unit["phones"])
        voiced = [unit["pitch_start"],unit["pitch_end"],*unit.get("pitch_anchors",())]
        return max(counts[labels],len(positions.get(labels,()))) if any(voiced) else 0

    ranked = sorted((unit for unit in units if priority(unit)),key=priority,reverse=True)
    tuned = {unit["file"] for unit in ranked[:limit]}
    zones = []
    address = 0
    for unit in units:
        file = unit["file"]
        has_options = file in tuned
        if has_options:
            span = len(SEMITONE_OFFSETS)+1
            remaining = KEY_COUNT-address%KEY_COUNT
            if remaining<span:
                address += remaining
            address += 1
            zones.extend((file,step) for step in SEMITONE_OFFSETS)
        selector,key,velocity = sample_address(address)
        if key!=unit["key"]:
            path = output/file
            with wave.open(str(path),"rb") as source:
                pcm = source.readframes(source.getnframes())
            write_sample(path,pcm,key)
        unit.update(selector=selector,key=key,velocity=velocity)
        address += 2 if has_options else 1
    return zones


def alternatives(pronunciations):
    frequent = pronunciations.most_common(3)
    threshold = max(9,frequent[0][1]*.20)
    return [(labels,count) for labels,count in frequent if count>=threshold]


def recording_sources(tracks):
    """Identify the editions actually represented by the selected regions."""
    sources = []
    remaining = set(tracks)
    if not remaining or remaining & EXCLUDED:
        raise ValueError("Expected nonempty inventory tracks without reserved chapters")
    for book, (archive, _, count, _) in BOOKS.items():
        offset = TRACK_OFFSETS[book]
        matched = remaining.intersection(range(offset + 1, offset + count + 1))
        if matched:
            sources.append(f"https://archive.org/details/{archive}")
            remaining -= matched
    if remaining:
        raise ValueError(f"Unknown recording tracks: {sorted(remaining)}")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("textgrids", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=SL_LIMIT)
    parser.add_argument("--tuned-samples", type=int, default=0,
                        help="Reserve adjacent keys for pitch choices in the Python renderer")
    parser.add_argument("--separate-excitation", action="store_true",
                        help="Use different overlap gains for vocal pulses and aperiodic excitation")
    args = parser.parse_args()
    if not BANK_RESERVE < args.budget <= V1_LIMIT:
        raise ValueError("Requested budget must fit the V1 limit including page overhead")
    max_samples = CATALOG_COUNT*KEY_COUNT
    if args.tuned_samples:
        if not 0<args.tuned_samples<=KEY_COUNT*CATALOG_COUNT//4:
            raise ValueError("Too many tuned regions for the sample catalogue")
        # At most two addresses can go unused at each catalogue boundary.
        max_samples -= len(SEMITONE_OFFSETS)*(args.tuned_samples+CATALOG_COUNT)
    manifest = json.loads((args.corpus / "clips.json").read_text())
    by_id = {row["id"]: row for row in manifest}
    decoded = args.corpus/"decoded"
    source_pcm = {}
    spectra = PhoneSpectra(lambda track: load_pcm(decoded,track,source_pcm))
    entries, counts, phones, exact, pronunciations, variants, typical, positions, scores = gather(
        by_id,args.textgrids,spectra)
    if not entries:
        raise ValueError("No aligned inventory phones")
    (args.output / "units").mkdir(parents=True)
    units, bound = choose(entries,counts,typical,positions,scores,spectra,decoded,
                          args.output,args.budget,max_samples,args.separate_excitation)
    zones = (place_tuned_samples(units,counts,positions,args.output,args.tuned_samples)
             if args.tuned_samples else [])
    pairs = {tuple(unit["phones"]) for unit in units
             if len(unit["phones"]) == 2 and "word" not in unit}
    half_phones = sorted({label for label in phones if label != SILENCE and
                          (label, SILENCE) in pairs and (SILENCE, label) in pairs})
    source_pairs = {labels for labels in exact if len(labels) == 2}
    populated = {unit["selector"] for unit in units}
    sources = recording_sources(unit["track"] for unit in units)
    report = {"speaker":"Cori Samuel", "source":sources[0] if len(sources) == 1 else sources,
              "rate":RATE, "budget_bytes":args.budget,
              "pcm_bytes":sum(2*unit["frames"] for unit in units),
              "sample_page_bytes":sum(unit["storage_bytes"] for unit in units),
              "worst_case_footprint_bytes":bound, "catalogues":len(populated),
              "context_samples":sum(len(unit["phones"]) >= 3 for unit in units),
              "phone_frames":typical,
              "aligned_phones":dict(phones), "fallback_phones":half_phones,
              "uncovered_fallback_phones":sorted(set(phones)-set(half_phones)-{SILENCE}),
              "diphones_observed":len(source_pairs),
              "diphones_stored":len(source_pairs & pairs),
              "diphone_occurrence_coverage":(sum(counts[key] for key in source_pairs & pairs) /
                                             max(1,sum(counts[key] for key in source_pairs))),
              "diphones_not_stored":[list(pair) for pair in sorted(source_pairs-pairs)],
              "observed_pronunciations":{word:labels for word,variants in pronunciations.items()
                                        for labels,count in variants.most_common(1) if count >= 2},
              "context_pronunciations":variants,
              "recorded_variants":{word:ranked for word,choices in pronunciations.items()
                                    if len(ranked:=alternatives(choices))>1},
              "intonation_zones":zones,
              "separate_excitation":args.separate_excitation,
              "units":units}
    serialized = json.dumps(report,ensure_ascii=False,separators=(",",":")) + "\n"
    footprint = bound + len(serialized.encode())
    if footprint >= args.budget:
        raise ValueError(f"Bank including playback metadata reserves {footprint:,} bytes")
    (args.output/"bank.json").write_text(serialized,encoding="utf-8")
    print(f"{len(units)} samples, {len(populated)} multisamples, max {bound:,} allocated bytes",
          flush=True)


if __name__ == "__main__":
    main()
