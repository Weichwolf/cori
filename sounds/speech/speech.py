#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Speak through the local PCM bank or generate a Blofeld Standard MIDI File."""

import argparse
from array import array
import codecs
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import struct
import subprocess
import sys
import tempfile
from time import perf_counter_ns
import wave

from bank import CHANNEL, CLAUSE_EDGE_SECONDS, RATE, SILENCE, VOWELS, WORD, chunks, join_weight, matches_words, phone, write_sample
from intonation import playback_zones, tuned_pcm
from midi_prosody import MidiProsody
from midi_speech import DIN_FRAMES, RELEASE_GUARD, din_schedule, note_messages, performance, play_notes


TIMING_PPQ = RATE // 2  # At 120 BPM each MIDI tick is exactly one audio frame.
PRELUDE = 0.45
PUNCTUATION = re.compile(r"[.!?;,:]+")
TITLE_BEFORE_PERIOD = re.compile(r"\b(?:dr|mr|mrs|ms|prof|st)$",re.IGNORECASE)
TITLE_PERIOD = re.compile(r"\b(dr|mr|mrs|ms|prof|st)\.")
STREAM_BREAK = re.compile(r"[.!?;,:]+(?:[\"'’]+)?(?:\s|$)|\n")
PHONE_EQUIVALENTS = {"ɜ": "ɜː", "ɒː": "ɔː", "u": "ʉː", "uː": "ʉː", "ɜ˞": "ɜː",
                     "ʔ": "t", "ɹˠ": "ɹ", "ɫ̩": "l", "ɘ": "ə", "ᵻ": "ɪ", "ɔː": "ɒː",
                     "eɪ": "ej", "aɪ": "aj", "aʊ": "aw", "ɔɪ": "ɔj", "əʊ": "əw"}
PHONE_SEQUENCES = {"iə": ("i", "ə"),"ʊə": ("ʊ", "ə"),"eə": ("ɛ", "ə")}
TARGET_PITCH_WEIGHT = 1.25
TARGET_DURATION_WEIGHT = 2.55
JOIN_COST = 2.8
JOIN_PITCH_WEIGHT = .92
JOIN_SPECTRUM_SCALE = 67
INTERNAL_TIMING_TOLERANCE = .095


def read_lexicon(path, *, aspirated=None):
    from labial import Pronunciations
    lexicon = Pronunciations()
    weights = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.strip().split()
        if len(fields) < 2:
            continue
        first_phone = 1
        while first_phone < len(fields) and re.fullmatch(r"[0-9.eE+-]+", fields[first_phone]):
            first_phone += 1
        labels = tuple(label for token in fields[first_phone:] if (label := phone(token))
                       and label != SILENCE)
        word = fields[0].lower()
        weight = float(fields[1]) if first_phone > 1 else 1.0
        if labels and weight > weights.get(word, -1):
            lexicon[word] = labels
            weights[word] = weight
            if "ʷ" in line:
                source = [p for p in fields[first_phone:] if phone(p) not in (None,SILENCE)]
                lexicon.rounded[word] = tuple(i for i,p in enumerate(source) if "ʷ" in p)
            elif word in lexicon.rounded:
                del lexicon.rounded[word]
            if aspirated is not None:
                if "ʰ" in fields[first_phone]:
                    aspirated.add(word)
                else:
                    aspirated.discard(word)
    # Older editions retain the ae ligature in these Greek and Latin loans.
    # Preserve the written word for alignment and prefer explicit dictionary entries.
    for spelling in ("phaenomena", "phaenomenon", "aera", "pandaemonium", "daemon", "daemons"):
        modern = spelling.replace("ae", "e")
        if modern in lexicon:
            lexicon.setdefault(spelling, lexicon[modern])
    rules = path.with_name("pronunciation-rules.json")
    if rules.exists():
        from word_forms import Lexicon
        return Lexicon(lexicon,rules)
    return lexicon


def link_comma(part,links):
    words = WORD.findall(chunks(part))
    return len(words)==1 and words[0] in links


def phrase_parts(text,links=(),trailing=()):
    normalized = TITLE_PERIOD.sub(r"\1",chunks(text))
    parts = re.split(f"({PUNCTUATION.pattern})",normalized)
    if links or trailing:
        for index in range(1,len(parts)-1,2):
            if (parts[index]=="," and link_comma(parts[index-1],links)
                    and WORD.search(parts[index+1])):
                parts[index] = " "
            elif (trailing and parts[index]=="," and index+2<len(parts)
                  and parts[index+2]=="," and WORD.search(parts[index-1])
                  and link_comma(parts[index+1],trailing)):
                parts[index] = " "
        return re.split(f"({PUNCTUATION.pattern})","".join(parts))
    return parts


def prepare_lexicon(text, dictionary, g2p):
    lexicon = read_lexicon(dictionary)
    tokens = set(WORD.findall(chunks(text)))
    if hasattr(lexicon,"expand"):
        lexicon.expand(tokens)
    missing = sorted(tokens - lexicon.keys())
    if missing and not g2p:
        extend_uk(lexicon, missing)
        return lexicon
    if missing and g2p:
        with tempfile.TemporaryDirectory(prefix="cori-pronunciation-") as directory:
            folder = Path(directory)
            words = folder / "words.txt"
            words.write_text("\n".join(missing) + "\n")
            new = folder / "new.dict"
            call = ["mfa", "g2p", str(words), g2p, str(new), "--num_jobs", "1", "--quiet"]
            environment = {key:value for key,value in os.environ.items() if key != "PYTHONPATH"}
            # MFA extracts and removes its G2P symbol table during a run.
            # Share downloaded archives but isolate each compiler's workspace.
            if root := environment.get("MFA_ROOT_DIR"):
                archives = Path(root)/"pretrained_models"
                if archives.is_dir():
                    scratch = folder/"mfa"
                    scratch.mkdir()
                    (scratch/"pretrained_models").symlink_to(archives.resolve(),target_is_directory=True)
                    environment["MFA_ROOT_DIR"] = str(scratch)
            subprocess.run(call, check=True, timeout=120, env=environment)
            additions = read_lexicon(new)
        lexicon.update(additions)
        lexicon.rounded.update(additions.rounded)
        missing = sorted(set(missing) - set(lexicon))
    if missing:
        raise ValueError(f"No pronunciation for {', '.join(missing)}. Enable the UK MFA G2P model.")
    return lexicon


def add_stream_pronunciations(voice, text):
    observed = voice.bank.get("observed_pronunciations", {})
    tokens = set(WORD.findall(chunks(text))) - observed.keys()
    if hasattr(voice.lexicon,"expand"):
        voice.lexicon.expand(tokens)
    missing = sorted(tokens - voice.lexicon.keys())
    if not missing:
        return
    extend_uk(voice.lexicon, missing)


def extend_uk(lexicon, missing):
    """Apply the same British IPA fallback in streaming and default batch mode."""
    phonemizer = shutil.which("espeak-ng")
    if phonemizer is None:
        raise ValueError(f"Install espeak-ng for live pronunciation of {', '.join(missing)}")
    # Send one sentence per token to get one IPA line per missing word.
    response = subprocess.run([phonemizer,"-q","--ipa=1","-v","en-gb","--stdin"],
                              input="\n".join(word+"." for word in missing)+"\n",
                              capture_output=True,text=True,timeout=1,check=True)
    lines = response.stdout.splitlines()
    if len(lines) != len(missing):
        raise ValueError(f"Could not obtain live pronunciations for {', '.join(missing)}")
    for word,line in zip(missing,lines,strict=True):
        phones = [label for raw in re.split(r"[_\s]+",line.strip())
                  if raw and (label := phone(raw)) and label != SILENCE]
        if not phones:
            raise ValueError(f"No live pronunciation for {word}")
        lexicon[word] = tuple(label for token in phones
                                   for label in PHONE_SEQUENCES.get(token,(token,)))


def db_distance(a, b):
    return min(abs(a-b) / 14, 1.7)


def pitch_distance(a, b):
    if a > 0 and b > 0:
        return min(abs(math.log2(a / b)) * 3.2, 1.6)
    return 0


def cost(unit, previous, start_pitch, end_pitch, duration):
    fit = TARGET_PITCH_WEIGHT*(pitch_distance(unit["pitch_start"],start_pitch)
                              + pitch_distance(unit["pitch_end"],end_pitch))
    fit += unit.get("closure_cost",0.) + unit.get("instability_cost",0.)
    elapsed = unit["stop"]-unit["start"]
    fit += TARGET_DURATION_WEIGHT*abs(math.log(elapsed/max(1,duration)))
    # Prefer quiet boundaries over a truncated syllable at a phrase edge.
    if unit["phones"][0] == SILENCE:
        fit += .18 * max(0, unit["level_start"] + 47)
    if unit["phones"][-1] == SILENCE:
        fit += .18 * max(0, unit["level_end"] + 47)
    if previous is None:
        return fit
    if (previous["track"] == unit["track"] and
            previous["source_stop"] == unit["source_start"]):
        return fit-.55
    fit += join_weight(unit["phones"][0])-1
    if previous["key"] == unit["key"]:
        # The next Note On can truncate the preceding release on the same key.
        fit += 1.15
    fit += .65*db_distance(unit["level_start"],previous["level_end"])
    if join_weight(unit["phones"][0]) > 1:
        # A missing pitch estimate can indicate a weak or irregular vowel edge.
        # Prefer stable alternatives when joining two recorded takes.
        missing = sum(value == 0 for value in (previous["pitch_end"], unit["pitch_start"]))
        level_step = abs(unit["level_start"] - previous["level_end"])
        fit += .8 * missing + .14 * max(0, level_step - 5)
    fit += JOIN_PITCH_WEIGHT*pitch_distance(unit["pitch_start"],previous["pitch_end"])
    outgoing = previous.get("band_end")
    incoming = unit.get("band_start")
    if outgoing and incoming:
        fit += sum(abs(a-b) for a,b in zip(outgoing,incoming,strict=True))/JOIN_SPECTRUM_SCALE
    return fit


def selection_pitch(pitches,ranges,targets,weight):
    """Move the source pitch goal to the predicted register, keeping phone movement."""
    if not 0<=weight<=1:
        raise ValueError("Expected selection pitch weight in [0,1]")
    result = list(pitches)
    for (first,last,word),(label,hz) in zip(ranges,targets,strict=True):
        if word!=label or hz<=0:
            raise ValueError("Expected a positive register for each word in order")
        voiced = [v for v in pitches[first:last+1] if v>0]
        if not voiced:
            continue
        centre = math.exp(sum(math.log(v) for v in voiced)/len(voiced))
        ratio = (hz/centre)**weight
        for j in range(first,last+1):
            result[j] *= ratio
    return result


def word_spans(units,index,end,targets,edges):
    """Estimate elapsed word fragments between the recorded phone centres."""
    length = sum(u["stop"]-u["start"] for u in units)
    if len(units)==2:
        # The silence bridge stores the two phone halves independently.
        cut = units[0]["stop"]-units[0]["start"]
        return [(cut,index in edges),(length-cut,False)]
    anchors = [0,*units[0].get("anchors",()),length]
    if len(anchors)!=end-index+1:
        raise ValueError("Missing phone centres for word timing")
    parts = []
    start = 0
    for j in range(index,end):
        if j in edges:
            left,right = anchors[j-index:j-index+2]
            stop = left+(right-left)*targets[j]/(targets[j]+targets[j+1])
            parts.append((stop-start,True))
            start = stop
    return [*parts,(length-start,False)]


def span_cost(parts,elapsed,goals,word):
    """Carry partial word time across joins and charge each completed word once."""
    penalty = 0.
    for length,complete in parts:
        elapsed += length
        if complete:
            if word>=0:
                error = abs(elapsed-goals[word])/RATE
                penalty += min(2.,max(0.,error-.015)/.065)
            word += 1
            elapsed = 0.
    return penalty,elapsed


def unreachable(unit,goals,start,end):
    """Charge one point per 100 cents of residual error over 100 ms."""
    loss = 0.
    for offset,low,high in unit.get("pitch_limits",()):
        goal = goals[min(start+offset,end)]
        if goal is not None:
            loss += max(0.,goal-high) if unit.get("reach_up") else max(0.,low-goal,goal-high)
    return loss*.0008


def choose_phrase(phones, inventory, pitch, durations, words=(), lexical=None, link_weight=0.,
                  span_weight=0.,targets=None,join_cost=None,repeat_cost=0.,lateral_cost=0.,
                  dental_cost=0.,dental_release=0.,register=None,extra_join_cost=0.):
    # The path keeps its last sample, since join cost depends on both sides.
    choices = [dict() for _ in phones]
    choices[0][None] = (0.0, [], 0.)
    if not math.isfinite(extra_join_cost) or extra_join_cost<0:
        raise ValueError("Expected nonnegative extra join cost")
    if not math.isfinite(dental_cost) or dental_cost<0:
        raise ValueError("Expected a nonnegative dental cost")
    if not math.isfinite(dental_release) or dental_release<0:
        raise ValueError("Expected a nonnegative dental release weight")
    if dental_cost:
        from dental import penalty as dental_penalty,targets_for,release_positions
        releases = release_positions(phones,words) if dental_release else ()
        dental = targets_for(phones,words)
    if not math.isfinite(lateral_cost) or lateral_cost<0:
        raise ValueError("Expected a nonnegative lateral cost")
    if not math.isfinite(repeat_cost) or repeat_cost < 0:
        raise ValueError("Expected nonnegative repetition cost")
    if not math.isfinite(span_weight) or span_weight<0:
        raise ValueError("Expected nonnegative word duration weight")
    if span_weight:
        targets = durations if targets is None else targets
        if not words or len(targets)!=len(phones) or min(targets)<=0:
            raise ValueError("Expected words and positive phone lengths for duration scoring")
        goals = [sum(targets[a:b+1]) for a,b,_ in words]
        edges = {0,*(b for _,b,_ in words)}
        word = -1
    if not math.isfinite(link_weight) or link_weight<0:
        raise ValueError("Expected nonnegative word link weight")
    boundaries = {last for _,last,_ in words[:-1]}
    lexical_edges = defaultdict(list)
    if lexical:
        for i,(first,_,_) in enumerate(words):
            for offset in range(min(3,len(words)-i)):
                _,end,_ = words[i+offset]
                if end<=first:
                    continue
                key = tuple(word for _,_,word in words[i:i+offset+1])
                for unit in lexical.get(key,()):
                    if unit["phones"][0]==phones[first] and unit["phones"][-1]==phones[end]:
                        lexical_edges[first].append((end,(unit,),False))
    accumulated = [0.0]
    for left,right in zip(durations,durations[1:]):
        accumulated.append(accumulated[-1]+(left+right)/2)
    for index in range(len(phones)-1):
        if span_weight and index and index-1 in edges:
            word += 1
        if not choices[index]:
            continue
        options = list(lexical_edges[index])
        for length in range(2,min(18,len(phones)-index)+1):
            key = tuple(phones[index:index+length])
            for unit in inventory.get(key,()):
                if matches_words(unit,index,boundaries):
                    options.append((index+length-1,(unit,),False))
        if not any(end == index+1 for end,_,_ in options):
            a,b = phones[index:index+2]
            halves = (inventory.get((a,SILENCE),()),inventory.get((SILENCE,b),()))
            options.extend((index+1,(left,right),True) for left in halves[0] for right in halves[1])
        if span_weight:
            fragments = [word_spans(units,index,end,targets,edges) for end,units,_ in options]
        if lateral_cost and "l" in phones[index:index+18]:
            from lateral import mismatch
            penalties = [lateral_cost*mismatch(units[0],phones,index,boundaries)
                         if not fallback and units[0].get("laterals") else 0.
                         for end,units,fallback in options]
        else:
            penalties = None
        if dental_cost and "d" in phones[index:index+18]:
            if penalties is None:
                penalties = [0.]*len(options)
            for option,(_,units,fallback) in enumerate(options):
                if not fallback and units[0].get("dentals"):
                    penalties[option] += dental_cost*dental_penalty(units[0],dental,index,releases,dental_release)
        if register is not None:
            pitch_goals,weight = register
            if penalties is None:
                penalties = [0.]*len(options)
            for option,(end,units,_) in enumerate(options):
                penalties[option] += weight*sum(unreachable(u,pitch_goals,index,end) for u in units)
        for rank,path,elapsed in choices[index].values():
            previous = path[-1][0] if path else None
            if repeat_cost:
                recent = set()
                age = 0
                for past, _ in reversed(path):
                    age += past["stop"]-past["start"]
                    if age > .6*RATE:
                        break
                    recent.add(past["file"])
            for option,(end,units,fallback) in enumerate(options):
                suggested = accumulated[end]-accumulated[index]
                next_rank = rank + JOIN_COST + (1.7 if fallback else 0)
                next_rank += extra_join_cost*len(units)
                if penalties is not None:
                    next_rank += penalties[option]
                if repeat_cost and any(u["file"] in recent for u in units):
                    next_rank += repeat_cost
                if boundaries and not fallback and end-index>=3:
                    # Both adjacent phones must lie strictly inside this take.
                    links = sum(j in boundaries for j in range(index+1,end-1))
                    next_rank -= link_weight*links
                if not fallback and units[0].get("boundary_weight"):
                    from phone_timing import boundary_error
                    next_rank += boundary_error(units[0],durations,index)
                if units[0].get("lexemes"):
                    next_rank -= .65
                next_rank += cost(units[0],previous,pitch[index],pitch[end],
                                  suggested if not fallback else durations[index]/2)
                if join_cost and previous is not None:
                    next_rank += join_cost(previous,units[0])
                if fallback:
                    next_rank += cost(units[1],units[0],pitch[index],pitch[end],durations[end]/2)
                elif (anchors := units[0].get("anchors")) and tuple(units[0]["phones"])==tuple(
                        phones[index:end+1]):
                    wanted = [accumulated[j] - accumulated[index] for j in range(index+1,end)]
                    next_rank += sum(min(1.8,abs(a-b)/(INTERNAL_TIMING_TOLERANCE*RATE))
                                     for a,b in zip(anchors,wanted,strict=True)) / (end-index)**.5
                    if pitch_anchors := units[0].get("pitch_anchors"):
                        pitch_cost = [pitch_distance(value,goal)
                                      for value,goal in zip(pitch_anchors,pitch[index+1:end],strict=True)
                                      if value]
                        if pitch_cost:
                            next_rank += TARGET_PITCH_WEIGHT*sum(pitch_cost)/len(pitch_cost)
                remaining = 0.
                if span_weight:
                    penalty,remaining = span_cost(fragments[option],elapsed,goals,word)
                    next_rank += span_weight*penalty
                last = units[-1]["key"],units[-1]["velocity"]
                if last not in choices[end] or next_rank < choices[end][last][0]:
                    choices[end][last] = (next_rank,path+[(unit,fallback) for unit in units],remaining)
    if not choices[-1]:
        raise ValueError("Bank cannot join phones "+" ".join(phones))
    return min(choices[-1].values(),key=lambda item:item[0])[1]


def word_position(index,count):
    if count <= 2:
        return "middle"
    if index < 2:
        return "start"
    if index >= count-2:
        return "end"
    return "middle"


def prosody_for(word, index, count, pronounced, bank, question):
    table = bank.get("prosody", {})
    shape = bank.get("phone_frames", {})
    durations = [shape.get(label,round(.071*RATE)) for label in pronounced]
    position = word_position(index,count)
    word_row = table.get("words", {}).get(word,{})
    learned = word_row.get(position) or word_row.get("any")
    profile = table.get("word_phones", {}).get(word)
    if profile and tuple(profile[0]) == tuple(pronounced):
        durations = [round(value*RATE/1000) for value in profile[1]]
    phrase = table.get("by_position", {}).get(position)
    pitch = table.get("mean_pitch", 214)
    if phrase and phrase[1]:
        pitch = phrase[1]
    contour = pitch,pitch
    if learned:
        duration_ms,f0,_ = learned[:3]
        scale = min(1.65,max(.48,duration_ms*RATE/(1000*sum(durations))))
        durations = [round(value*scale) for value in durations]
        if f0:
            endpoints = learned[3:] or (f0,f0)
            contour = tuple(.80*endpoint+.20*pitch for endpoint in endpoints)
    progress = (index+1)/count
    if question:
        contour = tuple(value*(1+.095*progress**2) for value in contour)
    elif position == "end":
        durations[-1] = round(durations[-1]*1.065)
    start,stop = contour
    pitches = [start+(stop-start)*phone_index/max(1,len(pronounced)-1)
               for phone_index in range(len(pronounced))]
    return durations,pitches


def read_voice(directory):
    bank = json.loads((directory/"bank.json").read_text())
    path = directory/"prosody.json"
    if path.exists():
        bank["prosody"] = json.loads(path.read_text())
    phrase_model = directory/"phrase-model.json"
    if phrase_model.exists():
        bank["phrase_model"] = json.loads(phrase_model.read_text())
        bank["directory"] = directory
        if positions := bank["phrase_model"].get("phone_boundaries"):
            from phone_timing import attach
            attach(bank["units"],positions,bank["phrase_model"].get("boundary_weight",0))
    model = directory/"prosody-midi.npz"
    if model.exists():
        bank["midi_prosody"] = MidiProsody(model)
    return bank


class Voice:
    """Preload pronunciation and unit lookup for successive short text blocks."""

    def __init__(self, bank, lexicon):
        self.bank = bank
        self.lexicon = lexicon
        self.expression = None
        if bank.get("phrase_model"):
            from expressive_midi import Expression
            from sample_onsets import BEND_RANGES
            if bank.get("bend_range") not in BEND_RANGES or bank.get("intonation_zones"):
                raise ValueError("Phrase pitch requires a dedicated bank with a supported bend range")
            self.expression = Expression(bank,bank["directory"])
        self.parse_clause = None
        if any(bank.get("phrase_model",{}).get(k) for k in ("breath_group","breath_choice","comma_context")):
            from clause_syntax import parser
            self.parse_clause = parser(bank["directory"]/"english.udpipe")
        self.clause_net = None
        if recurrent := bank.get("phrase_model",{}).get("clause_net"):
            from clause_net import unpack as unpack_clause
            self.clause_net = unpack_clause(recurrent["layers"])
        self.phrase_net = None
        if network := bank.get("phrase_model",{}).get("phrase_net"):
            from phrase_net import unpack
            from lexical_stress import load
            stress = self.expression.stress
            if stress is None:
                stress = load(bank["directory"]/"stress.dict")
            self.phrase_net = network,unpack(network["layers"]),stress
        self.inventory = defaultdict(list)
        self.lexical = defaultdict(list)
        self.inhalations = []
        dark = bank.get("phrase_model",{}).get("dark_l")
        if dark is None and bank.get("phrase_model",{}).get("lateral_cost"):
            raise ValueError("Lateral selection requires source labels")
        dental = bank.get("phrase_model",{}).get("dental_d")
        if dental is None and bank.get("phrase_model",{}).get("dental_cost"):
            raise ValueError("Dental selection requires source labels")
        self.bend_variants = None
        if bank.get("phrase_model",{}).get("bend_variants",{}).get("enabled"):
            from bend_variants import index
            self.bend_variants = index(bank["units"])
        instability = bank.get("phrase_model",{}).get("instability_weight",0.)
        self.reach = bank.get("phrase_model",{}).get("reach_weight",0.)
        if not math.isfinite(self.reach) or self.reach<0:
            raise ValueError("Invalid pitch reach weight")
        if not math.isfinite(instability) or instability<0:
            raise ValueError("Invalid pitch instability weight")
        for position,unit in enumerate(playback_zones(bank)):
            if "variant" in unit:
                continue
            if dental is not None and "d" in unit["phones"]:
                mask = dental.get(str(position),0)
                unit = dict(unit,dentals=[(j,bool(mask & (1<<j)))
                            for j,p in enumerate(unit["phones"]) if p=="d"])
            if dark is not None and "l" in unit["phones"]:
                mask = dark.get(str(position),0)
                unit = dict(unit,laterals=[(j,bool(mask & (1<<j)))
                            for j,p in enumerate(unit["phones"]) if p=="l"])
            if unit.get("inhale"):
                self.inhalations.append(unit)
                continue
            if unit.get("nucleus") or unit.get("aspirated") or unit.get("held_take"):
                continue
            if self.reach:
                from expressive_midi import pitch_limits
                limits = pitch_limits(unit,*self.expression.contour(unit["file"]),self.expression.bend_range)
                unit = dict(unit,pitch_limits=limits,reach_up=self.expression.model.get("reach_up",False))
            if instability:
                from expressive_midi import pitch_instability
                risk = pitch_instability(*self.expression.contour(unit["file"]))
                if risk:
                    unit = dict(unit,instability_cost=instability*risk)
            if lexemes := unit.get("lexemes"):
                self.lexical[tuple(lexemes)].append(unit)
            elif not unit.get("word"):
                self.inventory[tuple(unit["phones"])].append(unit)
        self.available = {label for key in self.inventory for label in key}
        self.selection = self.inventory
        if penalty := bank.get("phrase_model",{}).get("closure_cost"):
            from stop_closure import closure_options
            self.selection = closure_options(self.inventory,penalty,
                other_places=bank["phrase_model"].get("other_places",False))

    def recorded_context(self, previous, phones, following):
        left = tuple(previous[-3:])
        right = tuple(following[:3])
        for span in range(min(16,len(left)+len(phones)+len(right)),len(phones),-1):
            edges = span-len(phones)
            for before in range(max(0,edges-len(right)),min(len(left),edges)+1):
                after = edges-before
                key = left[len(left)-before:]+tuple(phones)+right[:after]
                if key in self.inventory:
                    return span
        return 0

    def choose_pronunciation(self, word, predicted, previous, following):
        options = self.bank.get("recorded_variants",{}).get(word)
        if not options or not (previous or following):
            return predicted
        given = self.recorded_context(previous,predicted,following)
        best = given,predicted
        common = max(count for _,count in options)
        for variant,count in options:
            if tuple(predicted)==tuple(variant) or any(p not in self.available for p in variant):
                continue
            span = self.recorded_context(previous,variant,following)
            rank = span-1.65+math.log(count/common)
            if rank>best[0]:
                best = rank,variant
        return best[1]

    def link_vowels(self, word, pronunciation, following):
        """Use the linking R of non-rhotic English within a spoken phrase."""
        if not (following and following[0][0] in VOWELS and word.endswith(("r", "re"))):
            return pronunciation
        if pronunciation[-1] not in ("ɑː", "ɜː", "ɒː", "ɔː", "ɛː", "ə"):
            return pronunciation
        if ("ɹ", following[0]) not in self.inventory:
            return pronunciation
        variants = self.bank.get("recorded_variants", {}).get(word, ())
        for sounds in [pronunciation, *(variant for variant, _ in variants)]:
            if (sounds[-1], "ɹ") in self.inventory and all(p in self.available for p in sounds):
                return (*sounds, "ɹ")
        return pronunciation

    def plan(self, text, *, observe_word=None, observe_pace=None, observe_target=None,
             continuing=False, next_word=None, observe_clause=None, previous_mark="."):
        inferred = {}
        comma_model = self.bank.get("phrase_model",{}).get("comma_context")
        right_context = {}
        if comma_model:
            from comma_context import contexts
            preview = next_word if isinstance(next_word,tuple) else ((next_word,) if next_word else ())
            next_word = preview[0] if preview else None
            right_context = contexts(text,self.bank["phrase_model"],preview)
        if self.parse_clause and self.bank["phrase_model"].get("breath_group"):
            from breath_group import plan_breaks
            text,inferred = plan_breaks(text,self.parse_clause,self.bank["phrase_model"]["breath_group"])
        word_count = 0
        links = self.bank.get("phrase_model",{}).get("linked_commas",())
        trailing = self.bank.get("phrase_model",{}).get("trailing_commas",())
        parts = [item for item in phrase_parts(text,links,trailing) if item]
        predictions = self.expression.targets(text,previous_mark) if self.expression else None
        articulation = []
        clauses = []
        substitutions = []
        lead = round(.018*RATE)
        current = lead
        timing = self.bank.get("prosody", {})
        pauses = timing.get("pauses_ms", {})
        comma_ms = timing.get("comma_ms", [])
        clause_words = 0
        prosody = self.bank.get("midi_prosody")
        for index,part in enumerate(parts):
            if PUNCTUATION.fullmatch(part.strip()):
                pause = pauses.get(part[-1])
                if part[-1] == "," and clause_words and comma_ms:
                    estimate = comma_ms[min(clause_words, len(comma_ms))-1]
                    if estimate is not None:
                        pause = estimate
                    model = self.bank.get("phrase_model",{}).get("comma_duration")
                    if model:
                        from comma_duration import predict
                        following = WORD.search(parts[index+1]) if index+1 < len(parts) else None
                        after = following.group() if following else next_word
                        if after:
                            pause = predict(model,clauses[-1]["words"],after)
                if reading := self.bank.get("phrase_model",{}).get("reading_pause"):
                    from reading_pause import PARAGRAPH, predict as reading_gap
                    tail = parts[index+1] if index+1<len(parts) else ""
                    token = WORD.search(tail)
                    if clause_words:
                        pause = reading_gap(reading,part[-1],clauses[-1]["words"],
                                            token.group() if token else next_word,pause)
                        if part[-1]=="." and pause is not None and PARAGRAPH.match(tail):
                            pause += reading.get("paragraph",0)
                if part=="," and word_count in inferred:
                    pause = inferred[word_count]
                elif part=="," and clause_words and word_count in right_context:
                    from comma_context import predict as comma_gap
                    pause = comma_gap(comma_model,*right_context[word_count],self.parse_clause,pause)
                if pause is not None:
                    extra = max(0,pause/1000-2*CLAUSE_EDGE_SECONDS)
                else:
                    extra = .21 if set(part)&{".","?","!"} else .065
                current += round(extra*RATE)
                if articulation:
                    # A streaming boundary must follow the previous Note Off.
                    last = articulation[-1]
                    release = last["at"] + last["frames"] + RELEASE_GUARD
                    current = max(current, release + 1 + lead)
                    if (self.inhalations and self.expression and clause_words
                            and (continuing or any(WORD.search(rest) for rest in parts[index+1:]))):
                        from inhalation import schedule,minimum_rest
                        if (part=="," and word_count in inferred
                                and self.bank["phrase_model"]["breath_group"].get("inhale")
                                and self.bank["phrase_model"].get("phrased_air")):
                            current = max(current,release+lead+minimum_rest(self.inhalations))
                        event = schedule(self.inhalations,release,current-lead,part[-1],clause_words,
                                         profile=self.bank.get("phrase_model",{}).get("phrased_air"))
                        if event:
                            articulation.append(event)
                clause_words = 0
                continue
            words = WORD.findall(part)
            if not words:
                continue
            clauses.append({"first_event":len(articulation), "words":words,
                            "before":parts[index-1].strip() if index else ""})
            clause_words = len(words)
            word_count += clause_words
            question = index+1<len(parts) and "?" in parts[index+1]
            desired,pitches,lengths = [SILENCE],[0],[round(.044*RATE)]
            observed = self.bank.get("observed_pronunciations",{})
            contexts = self.bank.get("context_pronunciations",{})
            forms = self.bank.get("phrase_model",{}).get("phrase_forms",{}).get("forms",{})
            preferred = [forms.get(w,{}).get("inside" if i else "initial") for i,w in enumerate(words)]
            pronunciations = [form or observed.get(w) or self.lexicon.get(w)
                              for form,w in zip(preferred,words,strict=True)]
            if self.bank.get("phrase_model", {}).get("verb_forms"):
                from verb_forms import verb_form
                for i in range(len(words)):
                    form = verb_form(words, i)
                    if form and all(p in self.available for p in form):
                        preferred[i] = pronunciations[i] = form
            prior = ()
            word_ranges = []
            for position,(word,pronunciation) in enumerate(zip(words,pronunciations,strict=True)):
                if not pronunciation:
                    raise ValueError(f"No pronunciation available for {word}")
                following = pronunciations[position+1] if position+1<len(words) else None
                context = "vowel" if following and following[0][0] in VOWELS else "consonant"
                contextual = contexts.get(word,{}).get(context if following else "end")
                pronunciation = contextual or preferred[position] or self.choose_pronunciation(
                    word,pronunciation,prior,following or ())
                pronunciation = self.link_vowels(word, pronunciation, following)
                if self.bank.get("phrase_model",{}).get("labial_glides") and "w" in self.available:
                    from labial import expand
                    pronunciation = expand(word,pronunciation,self.lexicon,self.inventory)
                pronounced = []
                for label in pronunciation:
                    actual = label if label in self.available else PHONE_EQUIVALENTS.get(label,"ə")
                    if actual not in self.available:
                        actual = "ə" if "ə" in self.available else next(iter(sorted(self.available-{SILENCE})))
                    if actual != label:
                        substitutions.append((label,actual))
                    pronounced.append(actual)
                duration,pitch = prosody_for(word,position,len(words),pronounced,self.bank,question)
                if prosody:
                    duration,pitch = prosody.adjust(word,position,len(words),pronounced,prior,
                                                    following or (),duration,pitch)
                mark = parts[index+1].strip() if index+1<len(parts) else "."
                if observe_word is not None:
                    observe_word(words,position,pronounced,mark,duration)
                if rhythm := self.bank.get("phrase_model",{}).get("word_rhythm"):
                    from word_rhythm import adjust
                    duration = adjust(rhythm,words,position,pronounced,mark,duration)
                if timing_model := self.bank.get("phrase_model",{}).get("vowel_duration"):
                    from vowel_duration import adjust as adjust_vowels
                    duration = adjust_vowels(timing_model,pronounced,duration,position+1==len(words))
                if pace := self.bank.get("phrase_model",{}).get("word_pace"):
                    from word_pace import adjust as adjust_pace
                    duration = adjust_pace(pace,timing["words"],words,position,pronounced,mark,duration)
                prior = pronounced
                word_ranges.append((len(desired),len(desired)+len(pronounced)-1,word))
                desired.extend(pronounced)
                pitches.extend(pitch)
                lengths.extend(duration)
            desired.append(SILENCE)
            pitches.append(0)
            lengths.append(round(.044*RATE))
            if breaks := self.bank.get("phrase_model",{}).get("phrase_break"):
                from phrase_break import lengthen
                lengths = lengthen(words,word_ranges,lengths,breaks)
            if observe_pace is not None:
                for position,(start,last,_) in enumerate(word_ranges):
                    observe_pace(words,position,desired[start:last+1],mark,lengths[start:last+1])
            link_weight = self.bank.get("phrase_model",{}).get("link_weight",0.)
            if self.expression:
                word_targets = [next(predictions) for _ in word_ranges]
                if self.phrase_net:
                    from phrase_net import adjust
                    network,params,stress = self.phrase_net
                    lengths,word_targets = adjust(network,params,words,mark,desired,word_ranges,
                                                  lengths,word_targets,timing["words"],stress)
                if cadence := self.bank["phrase_model"].get("cadence"):
                    from cadence import adjust as adjust_cadence
                    word_targets = adjust_cadence(cadence,word_targets,mark)
                if gain := self.bank["phrase_model"].get("phrase_contrast"):
                    from cadence import contrast
                    word_targets = contrast(word_targets,word_ranges,lengths,gain)
                if register := self.bank["phrase_model"].get("phrase_register"):
                    from phrase_register import adjust as adjust_register
                    before = parts[index-1].strip() if index else previous_mark
                    word_targets = adjust_register(register,before,words,mark,word_targets)
                if self.clause_net is not None:
                    from clause_net import adjust as adjust_clause
                    lengths,word_targets = adjust_clause(
                        self.clause_net,self.bank["phrase_model"]["clause_net"],
                        words,mark,desired,word_ranges,lengths,word_targets)
                if reading := self.bank["phrase_model"].get("reading_register"):
                    from reading_register import adjust as adjust_reading
                    word_targets = adjust_reading(reading,words,mark,word_targets)
                if weights := self.bank["phrase_model"].get("stress_clock"):
                    from stress_clock import adjust as adjust_stress
                    if not self.phrase_net:
                        raise ValueError("Stress timing requires the stress-aware phrase network")
                    lengths = adjust_stress(words, desired, word_ranges, lengths,
                                            self.phrase_net[2], weights)
                if observe_clause is not None:
                    observe_clause(words, mark, desired, word_ranges, lengths, word_targets)
                if weight := self.bank["phrase_model"].get("selection_pitch"):
                    pitches = selection_pitch(pitches,word_ranges,word_targets,weight)
            if emphasis := self.bank.get("phrase_model",{}).get("phrase_emphasis"):
                from phrase_emphasis import adjust as adjust_emphasis
                lengths = adjust_emphasis(emphasis, words, desired, word_ranges, lengths)
            if budget := self.bank.get("phrase_model",{}).get("breath_choice"):
                from breath_choice import pace
                lengths = pace(words,word_ranges,lengths,self.parse_clause,budget)
            opening = repeat_ms = None
            if (mark=="," and word_count not in inferred
                    and (boundary := self.bank.get("phrase_model",{}).get("boundary_time"))):
                from boundary_time import adjust
                from reading_pause import predict as reading_gap
                token = WORD.search(parts[index+2]) if index+2<len(parts) else None
                after = token.group() if token else next_word
                reading = self.bank["phrase_model"]["reading_pause"]
                gap = reading_gap(reading,mark,words,after,None)
                if gap is not None:
                    a,b,_ = word_ranges[-1]
                    opening = boundary.get("open_ms")
                    repeat_ms = boundary.get("repeat_ms")
                    lengths[a:b+1] = adjust(
                        boundary,words,after,desired[a:b+1],lengths[a:b+1],gap)
            if observe_target is not None:
                for position,(start,last,_) in enumerate(word_ranges):
                    observe_target(words,position,desired[start:last+1],mark,lengths[start:last+1])
            if self.expression and "reading_rate" in self.bank["phrase_model"]:
                from reading_rate import scale
                lengths = scale(self.bank["phrase_model"]["reading_rate"],lengths)
            targets = lengths
            if self.expression:
                lengths = self.expression.source_lengths(lengths,word_ranges,word_targets,desired)
            flank_cost = None
            if self.expression and self.bank["phrase_model"].get("flank_weight"):
                flank_cost = self.expression.flank_cost
            register = None
            if self.reach:
                goals = [None]*len(desired)
                for (lo,hi,_),(_,hz) in zip(word_ranges,word_targets,strict=True):
                    goals[lo:hi+1] = [1200*math.log2(hz/214)]*(hi-lo+1)
                register = goals,self.reach
            selected = choose_phrase(desired,self.selection,pitches,lengths,word_ranges,self.lexical,
                                     link_weight,self.bank.get("phrase_model",{}).get("span_weight",0.),targets,flank_cost,
                                     self.bank.get("phrase_model",{}).get("repeat_cost",0.),
                                     self.bank.get("phrase_model",{}).get("lateral_cost",0.),
                                     self.bank.get("phrase_model",{}).get("dental_cost",0.),
                                     self.bank.get("phrase_model",{}).get("dental_release",0.),register,
                                     self.bank.get("phrase_model",{}).get("extra_join_cost",0.))
            if self.expression:
                if opening is not None:
                    if not 0<opening<=250:
                        raise ValueError("Invalid final vowel opening threshold")
                    selected = self.expression.open_vowels(
                        selected,lengths,opening,{end for _,end,_ in word_ranges[:-1]},
                        first=word_ranges[-1][0])
                annotated = self.expression.annotate(selected,desired,lengths,word_ranges,iter(word_targets),
                                                     targets,repeat_ms=repeat_ms)
            else:
                annotated = ((unit,fallback,None) for unit,fallback in selected)
            if self.bank.get("phrase_model",{}).get("word_clock"):
                from word_clock import mark_words
                annotated = mark_words(annotated,word_ranges,targets)
            for unit,fallback,targets in annotated:
                articulation.append({"at":max(0,current-unit["start"]),
                                     "file":unit["file"],"frames":unit["frames"],
                                     "centre":unit["start"],"stop":unit["stop"],
                                     "pitch_start":unit["pitch_start"],"pitch_end":unit["pitch_end"],
                                     "key":unit["key"],"velocity":unit["velocity"],
                                     "phones":unit["phones"],"fallback":fallback,
                                     "selector":unit["selector"]})
                if "loop" in unit:
                    from vowel_loop import LEAD
                    articulation[-1].update(loop=unit["loop"],gate=unit["stop"]-LEAD)
                for field in ("max_gate","energy_targets","pitch_shape","accent_targets","direction_targets","word_cuts","recorded_stop"):
                    if field in unit:
                        articulation[-1][field] = unit[field]
                if targets is not None:
                    articulation[-1]["pitch_targets"] = targets
                if "sample_increment" in unit:
                    articulation[-1]["sample_increment"]=unit["sample_increment"]
                articulation[-1]["source_join"]=(unit["track"],unit["source_start"],unit["source_stop"])
                current += unit["stop"]-unit["start"]
        if not articulation:
            raise ValueError("Text contains no speakable words")
        total = max(current,max(item["at"]+item["frames"] for item in articulation))
        return {"rate":RATE,"events":articulation,"frames":total+round(.06*RATE),
                "advance":current-lead, "clauses":clauses,
                "substitutions":substitutions,
                "fallback_events":sum(event["fallback"] for event in articulation)}


def plan(text, bank, lexicon):
    return Voice(bank,lexicon).plan(text)


def pcm_file(bank, relative, *, raw=False, expected_rate=None):
    with wave.open(str(bank / relative), "rb") as stream:
        rate = stream.getframerate()
        if ((stream.getnchannels(),stream.getsampwidth()) != (1,2)
                or rate not in (RATE,RATE//2) or expected_rate not in (None,rate)):
            raise ValueError(f"Unexpected sample WAV format in {relative}")
        samples = array("h")
        samples.frombytes(stream.readframes(stream.getnframes()))
        if sys.byteorder != "little":
            samples.byteswap()
    if not raw and rate != RATE:
        from intonation import increment
        return tuned_pcm(samples,increment(0,rate))
    return samples


def event_pcm(bank, event, cache):
    file = event["file"]
    rate = event.get("sample_increment")
    key = file,rate,event["frames"] if "loop" in event else 0
    if key not in cache:
        samples = pcm_file(bank,file)
        if "loop" in event:
            from vowel_loop import extend, release
            gate = event["gate"]
            samples = extend(samples,event["loop"],gate+len(release())).astype(float)
            samples[gate:] *= release()
        cache[key] = tuned_pcm(samples,rate) if rate else samples
    return cache[key]


def direct_render(bank, score, output, peak_db):
    if score.get("bend_range"):
        from functools import lru_cache
        from intonation import mix_bent
        import numpy as np

        @lru_cache(maxsize=256)
        def load(file):
            return pcm_file(bank,file,raw=True)

        mix = mix_bent(score,load)
        gain = 32767 * 10 ** (peak_db / 20) / max(1,np.max(np.abs(mix)))
        write_sample(output,np.rint(mix*gain).astype("<i2").tobytes())
        return
    mix = array("i", [0]) * score["frames"]
    loaded = {}
    for event in score["events"]:
        sample = event_pcm(bank,event,loaded)
        for at, value in enumerate(sample[:event["frames"]], event["at"]):
            mix[at] += value
    gain = 32767 * 10 ** (peak_db / 20) / max(1,max(map(abs,mix)))
    audio = array("h", (round(sample * gain) for sample in mix))
    if sys.byteorder != "little":
        audio.byteswap()
    write_sample(output,audio.tobytes())


def multi_dump():
    """Configure the single speech part in the edit buffer."""
    header = b"Cori Speech     " + bytes((0,115,55,1,0,2,4,11,12)) + bytes(7)
    body = bytearray(header)
    for i in range(16):
        bank,program,level,channel,mode = (
            (6,126,127,CHANNEL+2,7) if i==0 else
            (6,127,117,5,64) if i==1 else (0,0,100,1,64))
        body.extend(bytes((bank,program,level,64,0,64,64,channel,0,127,1,127,mode,63))+bytes(10))
    return bytes((0xf0,0x3e,0x13,127,0x11,127,0))+body+bytes((sum(body)&127,0xf7))


def to_midi(score, path):
    from smf_writer import sysex_event, track

    to_tick = lambda frame: round(TIMING_PPQ*2*frame/RATE)
    lead = round(PRELUDE*RATE)
    end = to_tick(lead+score["frames"]+round(.15*RATE))
    notes = [(to_tick(lead+frame), message) for frame,message in note_messages(score)]
    conductor = [(0,b"\xff\x51\x03\x07\xa1\x20")]
    setup = [sysex_event(round(.035*2*TIMING_PPQ),multi_dump())]
    tracks = (conductor,setup,notes)
    path.write_bytes(b"MThd"+struct.pack(">IHHH",6,1,len(tracks),TIMING_PPQ)+
                     b"".join(track(events,end) for events in tracks))


def join_offset(left, right, stop, centre, displacement):
    """Balance overlapping sample tails using only MIDI onset timing."""
    import numpy as np

    width = round(.005 * RATE)
    outer = round(.011 * RATE)
    # Estimate the natural level on either side of the stored crossfades.
    before = left[max(0, stop-outer):stop-width]
    after = right[centre+width:centre+outer]
    if stop <= width or min(len(before), len(after)) < width//2:
        return 0
    levels = np.array([np.mean(before**2), np.mean(after**2)])
    if levels.min() < 100**2:
        return 0

    radius = round(.003 * RATE / 4) * 4
    shifts = np.arange(-radius, radius+1, 4)
    time = np.arange(-width, width, 3)
    outgoing = np.interp(stop+time, np.arange(len(left)), left, left=0, right=0)
    indices = centre + displacement + time[None, :] - shifts[:, None]
    incoming = right[indices.clip(0, len(right)-1)]
    incoming[(indices < 0) | (indices >= len(right))] = 0
    power = (outgoing + incoming)**2
    # Sample early, central and late windows against a linear ramp in dB.
    span = len(time)//2
    measured = np.array([power[:, start:start+span].mean(axis=1)
                         for start in (0, span//2, len(time)-span)])
    expected = np.linspace(np.log(levels[0]), np.log(levels[1]), 5)[1:-1]
    error_db = (10/math.log(10)) * (np.log(measured+1)-expected[:, None])
    loss = np.mean(error_db**2, axis=0) + 3*(shifts/radius)**2
    return int(shifts[np.argmin(loss)])


def align_joins(score, directory):
    """Preserve connected takes and smooth joins inside vowels and sonorants."""
    import numpy as np

    cache = {}
    events = score["events"]
    for index, current in enumerate(events[1:], 1):
        previous = events[index-1]
        label = current["phones"][0]
        outgoing = previous.get("source_join")
        incoming = current.get("source_join")
        displacement = previous["at"] + previous["stop"] - current["at"] - current["centre"]
        if abs(displacement) > round(.004*RATE) or current["key"] == previous["key"]:
            continue
        if (outgoing and incoming and outgoing[0] == incoming[0] and outgoing[2] == incoming[1]
                and previous.get("sample_increment") == current.get("sample_increment")):
            shift = displacement
        elif previous["phones"][-1] == label and join_weight(label) > 1:
            left, right = (np.asarray(event_pcm(directory, event, cache), dtype=float)
                           for event in (previous, current))
            shift = join_offset(left, right, previous["stop"], current["centre"], displacement)
        else:
            continue
        onset = current["at"] + shift
        if onset > previous["at"] and (index+1 == len(events) or onset < events[index+1]["at"]):
            current["at"] = onset
    score["frames"] = max(score["frames"], max(event["at"]+event["frames"] for event in events))


def protect_direct_releases(score):
    """Finish a direct PCM region before another velocity retriggers its key."""
    last = {}
    delay = 0
    for event in score["events"]:
        prior = last.get(event["key"])
        if prior is not None:
            end = prior["at"] + prior["frames"]
            delay = max(delay, end + DIN_FRAMES - event["at"])
            if event["at"] + delay < end + RELEASE_GUARD + DIN_FRAMES:
                prior["gate"] = prior["frames"]
        event["at"] += delay
        last[event["key"]] = event
    score["advance"] += delay
    score["frames"] += delay


def compile_voice(text, voice, bank_directory, *, continuing=False, next_word=None, previous_mark="."):
    score = voice.plan(text,continuing=continuing,next_word=next_word,previous_mark=previous_mark)
    if limit := voice.bank.get("phrase_model",{}).get("sustain_clock_ms"):
        from word_clock import sustain_words
        expr = voice.expression
        if not expr or not expr.model.get("word_clock"):
            raise ValueError("Sustain timing requires word boundaries")
        times,bends,_,_ = expr.initial_wheel(score)
        sustain_words(score,times,bends,expr.bend_range,limit,
                      final_only=not expr.model.get("sustain_interior"))
    align_joins(score,bank_directory)
    if ms := voice.bank.get("phrase_model",{}).get("stop_closure_ms"):
        from stop_closure import separate
        separate(score,bank_directory,ms)
    if voice.expression:
        voice.expression.compile(score)
    elif "messages" not in score and not voice.bank.get("bend_range"):
        protect_direct_releases(score)
    if voice.bank.get("phrase_model", {}).get("din_schedule"):
        schedule = din_schedule
        if voice.bank["phrase_model"].get("defer_balance"):
            from midi_speech import schedule_balance
            schedule = schedule_balance
        score["messages"] = [(t, list(m)) for t, m in schedule(note_messages(score))]
        if moves := score.pop("release_moves",None):
            from join_phase import shift_releases
            shift_releases(score["messages"],moves)
        if spans := score.pop("stop_spans",None):
            from stop_join import scheduled
            score["messages"] = scheduled(score["messages"],spans)
        if radius := voice.bank["phrase_model"].get("phase_chain_frames"):
            from phase_chain import refine
            refine(score["messages"],voice.bank,voice.expression.load,radius)
    if scale := voice.bank.get("phrase_model",{}).get("cc_scale"):
        from breath import scale_controllers
        scale_controllers(score["messages"],scale)
    if model := voice.bank.get("phrase_model",{}).get("bend_filter"):
        from bend_filter import correct
        correct(score,voice.expression,model)
    if voice.expression and voice.bend_variants:
        from bend_variants import route
        route(score,voice.bend_variants,voice.expression.bend_range)
    return score


def read_blocks(stream,links=(),trailing=(), *, lookahead=False,paragraphs=False):
    """Flush complete clauses, with a bounded lookahead for unpunctuated text."""
    pending = ""
    # Count line breaks even when the period and each newline arrive in
    # separate reads. Dispatch the preceding sentence immediately.
    breaks = None
    decoder = codecs.getincrementaldecoder("utf-8")()
    while block := stream.read1(1024):
        pending += decoder.decode(block)
        while pending:
            match = None
            next_word = None
            start = 0
            for candidate in STREAM_BREAK.finditer(pending):
                mark = candidate.group()
                left = pending[start:candidate.start()]
                if mark.strip()=="." and TITLE_BEFORE_PERIOD.search(left):
                    continue
                if links and mark.strip()=="," and "\n" not in mark and link_comma(left,links):
                    start = candidate.end()
                    continue
                if trailing and mark.strip()=="," and "\n" not in mark and WORD.search(left):
                    # Wait only while the next word can still be a trailing aside.
                    tail = chunks(pending[candidate.end():]).lstrip(" \t")
                    token = WORD.match(tail)
                    if token and token.group() in trailing and tail[token.end():].lstrip(" \t").startswith(","):
                        start = candidate.end()
                        continue
                    if not tail or (token and not tail[token.end():].strip(" \t")
                                    and any(w.startswith(token.group()) for w in trailing)):
                        break
                if lookahead and mark.strip()=="," and "\n" not in mark:
                    tail = chunks(pending[candidate.end():].split("\n",1)[0])
                    if lookahead>1:
                        from comma_context import preview_words
                        next_word = preview_words(tail,lookahead,"\n" in pending[candidate.end():])
                        if next_word is None:
                            break
                    else:
                        token = WORD.search(tail)
                        if "\n" not in pending[candidate.end():] and (
                                not token or tail[token.end():] in ("","'")):
                            break
                        next_word = token.group() if token else None
                match = candidate
                break
            words = list(WORD.finditer(pending))
            end = match.end() if match else 0
            if len(words)>22 and (not end or words[21].end()<end):
                end = words[21].end()
                next_word = None
            if not end:
                break
            text,pending = pending[:end],pending[end:]
            if paragraphs:
                if breaks is not None and not WORD.search(text):
                    breaks += text.count("\n")
                    if breaks>=2:
                        yield None
                        breaks = None
                if WORD.search(text):
                    breaks = int(text.endswith("\n")) if text.rstrip().rstrip("\"'’").endswith(".") else None
            if WORD.search(text):
                yield (text,next_word) if lookahead else text
    pending += decoder.decode(b"",final=True)
    if WORD.search(pending):
        yield (pending,None) if lookahead else pending


def stream_midi(voice, directory):
    if voice.expression:
        # Cache the shared sustain spectra before accepting the first text block.
        for choices in voice.expression.nuclei.values():
            for unit in choices:
                voice.expression.flank(unit,True)
                voice.expression.flank(unit,False)
        # Cache per-unit pitch estimates before accepting the first block
        # for configurations with little remaining delivery headroom.
        if (voice.expression.model.get("wheel_residual",{}).get("steady")
                or voice.expression.model.get("final_hold")
                or voice.expression.model.get("bend_variants")):
            for file in voice.expression.units:
                voice.expression.contour(file)
        if filter_model := voice.expression.model.get("bend_filter"):
            from bend_filter import options
            options(tuple(voice.expression.parallel_bp12),voice.expression.model["balance_depth"],
                    filter_model["limit"])
    print(json.dumps({"sample_rate":RATE,"format":"timed MIDI channel messages"}),flush=True)
    cursor = round(PRELUDE*RATE)
    links = voice.bank.get("phrase_model",{}).get("linked_commas",())
    trailing = voice.bank.get("phrase_model",{}).get("trailing_commas",())
    model = voice.bank.get("phrase_model",{})
    reading = model.get("reading_pause",{})
    paragraph = reading.get("paragraph",0)
    lookahead = model.get("comma_context",{}).get("width") or bool(
        model.get("comma_duration") or "," in reading.get("weights",{}))
    previous_mark = "."
    for block in read_blocks(sys.stdin.buffer,links,trailing,lookahead=lookahead,paragraphs=bool(paragraph)):
        if block is None:
            cursor += round(RATE*paragraph/1000)
            continue
        clause,next_word = block if lookahead else (block,None)
        start = perf_counter_ns()
        add_stream_pronunciations(voice,clause)
        score = compile_voice(clause,voice,directory,continuing=True,next_word=next_word,
                              previous_mark=previous_mark)
        if model.get("phrase_register"):
            parts = phrase_parts(clause,links,trailing)
            previous_mark = parts[-2].strip() if len(parts)>1 and not WORD.search(parts[-1]) else "."
        messages = note_messages(score)
        for frame,payload in messages:
            print(json.dumps({"frame":cursor+frame,"midi":list(payload)}))
        # File padding belongs only to the outer edges of a performance.
        spacing = DIN_FRAMES if model.get("din_schedule") else 1
        cursor += max(score["advance"], messages[-1][0]+spacing)
        print(json.dumps({"buffer_end":cursor,
                          "compile_ms":round((perf_counter_ns()-start)/1e6,3)}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="Spoken text. Reads stdin when omitted.")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--g2p", help="Optional MFA UK English G2P model for missing words")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--from-midi", type=Path, help="Replay a compiled MIDI file")
    parser.add_argument("--stream", action="store_true", help="Read clauses and emit timed MIDI from stdin")
    parser.add_argument("--preroll", type=float, default=PRELUDE)
    parser.add_argument("--peak-db", type=float, default=-1.0)
    parser.add_argument("--player", help="Audio player to use when no output is requested")
    args = parser.parse_args()
    if not -100 <= args.peak_db <= 0:
        parser.error("--peak-db must be between -100 and 0 dBFS")
    # MIDI replay needs only the playback manifest and its PCM regions.
    bank = (json.loads((args.bank/"bank.json").read_text())
            if args.from_midi else read_voice(args.bank))
    dictionary = args.dictionary or args.bank/"pronunciation.dict"
    if args.stream:
        if args.text or args.wav or args.from_midi or args.midi or args.plan:
            parser.error("--stream reads stdin and writes timed MIDI to stdout")
        stream_midi(Voice(bank,read_lexicon(dictionary)),args.bank)
        return
    if args.from_midi:
        if args.text or args.midi:
            parser.error("--from-midi accepts a score rather than text")
        score = performance(args.from_midi,bank,args.preroll)
    else:
        text = " ".join(args.text) if args.text else sys.stdin.read()
        lexicon = prepare_lexicon(text,dictionary,args.g2p)
        score = compile_voice(text,Voice(bank,lexicon),args.bank)
    if args.plan:
        args.plan.write_text(json.dumps(score,ensure_ascii=False,indent=2)+"\n")
    if args.midi:
        to_midi(score,args.midi)
    play = not args.midi and not args.wav and not args.plan
    if args.wav or play:
        playback = score if args.from_midi else play_notes(note_messages(score),bank)
    if args.wav:
        direct_render(args.bank,playback,args.wav,args.peak_db)
    if play:
        player = args.player or shutil.which("paplay") or shutil.which("aplay")
        if not player:
            raise SystemExit("No audio player found. Use --wav or set --player.")
        with tempfile.TemporaryDirectory(prefix="cori-speech-") as directory:
            output = Path(directory) / "speech.wav"
            direct_render(args.bank,playback,output,args.peak_db)
            subprocess.run([player,str(output)],check=True,timeout=score["frames"]/RATE+20)


if __name__ == "__main__":
    main()
