#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Choose sustained vowel notes and compile a shared MIDI wheel contour."""

from collections import defaultdict
from functools import lru_cache, partial
from math import gcd

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import firwin, resample_poly

from experiments.archive.bank import CHANNEL, RATE, matches_words
from inference.frontend.text import SILENCE, VOWELS
from experiments.archive.build_bank import MAX_VOWEL_PITCH, MIN_VOWEL_PITCH
from experiments.archive.intonation import PHASE_ONE, increment
from experiments.archive.measure_joins import ANALYSIS_RATE, FRAME, filters
from experiments.archive.midi_speech import note_messages
from experiments.archive.phrase_pitch import CENTER_HZ, predict
from experiments.archive.sample_onsets import WHEEL_CENTER, center_onsets, limit_wheel
from experiments.archive.speech import pcm_file

HOP = round(.004*RATE)
MARGIN = .017*RATE


def pitch_instability(times,hz):
    """Score large register jumps within a contiguous voiced region."""
    if len(hz)<2:
        return 0.
    jumps = abs(1200*np.diff(np.log2(hz)))
    adjacent = np.diff(times)<=.017*RATE
    return float(np.clip((np.max(jumps[adjacent],initial=0.)-280)/500,0,1))


def pitch_limits(unit,times,hz,bend_range):
    """Estimate the reachable log pitch interval on each voiced source frame."""
    from experiments.archive.phone_envelope import anchors_for

    marks = np.array(anchors_for(unit))
    nearest = abs(times[:,None]-marks).argmin(1)
    distance = np.minimum(times,unit["stop"]-times)*1000/RATE
    margin = np.clip(45+10*(distance-5),45,bend_range*75)
    cents = 1200*np.log2(hz/214)
    return list(zip(nearest.tolist(),(cents-margin).tolist(),(cents+margin).tolist()))


def sampled_pitch(signal,times):
    """Batch the 30 ms autocorrelations used by build_bank.level_and_pitch."""
    if not len(times):
        return np.empty(0)
    half = round(.015*RATE)
    low,high = RATE//MAX_VOWEL_PITCH,RATE//MIN_VOWEL_PITCH
    indices = times[:,None]+np.arange(-half,half)
    valid = (indices>=0)&(indices<len(signal))
    frames = signal[indices.clip(0,len(signal)-1)].astype(float)
    frames[~valid] = 0
    counts = valid.sum(axis=1)
    frames -= (frames.sum(axis=1)/counts)[:,None]
    frames[~valid] = 0
    # Zero padding through the last requested lag prevents cyclic overlap.
    size = 1<<(2*half+high-1).bit_length()
    corr = np.fft.irfft(abs(np.fft.rfft(frames,n=size))**2)
    band = corr[:,low:high]
    peaks = (band>corr[:,low-1:high-1]) & (band>=corr[:,low+1:high+1])
    peak = np.where(peaks,band,0).max(axis=1)
    threshold = np.maximum(.52*corr[:,0],.9*peak)
    candidates = peaks & (band>threshold[:,None])
    voiced = (counts>=half) & (corr[:,0]>=counts*45**2) & candidates.any(axis=1)
    return np.where(voiced,np.round(RATE/(low+candidates.argmax(axis=1)),2),0.)


def edge(left, right):
    if left["key"] == right["key"]:
        return 50
    bands = zip(left["band_end"] or [], right["band_start"] or [])
    return (abs(left["level_end"]-right["level_start"])/5
            + abs(left["pitch_end"]-right["pitch_start"])/22
            + sum(abs(a-b) for a,b in bands)/38)


class Expression:
    def __init__(self, bank, directory):
        self.directory = directory
        # The analysis and both provisional MIDI passes use the same immutable bank.
        self.load = lru_cache(maxsize=256)(partial(pcm_file,directory,raw=True))
        self.analysis_pcm = lru_cache(maxsize=128)(partial(pcm_file,directory))
        factor = max(RATE,ANALYSIS_RATE)//gcd(RATE,ANALYSIS_RATE)
        self.analysis_filter = firwin(20*factor+1,1/factor,window=("kaiser",5.))
        self.analysis_window = np.hanning(FRAME+1)[:-1]
        self.detune = bank.get("osc_detune",64)
        self.bend_range = bank["bend_range"]
        self.parallel_bp12 = bank.get("parallel_bp12")
        self.units = {u["file"]:u for u in bank["units"]}
        self.held_takes = defaultdict(list)
        self.nuclei = defaultdict(list)
        self.transitions = defaultdict(list)
        self.releases = {}
        for unit in self.units.values():
            if "variant" in unit:
                continue
            if unit.get("held_take"):
                self.held_takes[tuple(unit["phones"])].append(unit)
            elif unit.get("nucleus"):
                self.nuclei[unit["phones"][0]].append(unit)
            elif unit.get("aspirated"):
                self.releases[tuple(unit["phones"])] = unit
            elif not unit.get("lexemes"):
                self.transitions[tuple(unit["phones"])].append(unit)
        if self.releases:
            from inference.frontend.lexicon import read_lexicon
            self.aspirated = set()
            read_lexicon(directory/"pronunciation.dict",aspirated=self.aspirated)
        self.weights = filters()
        self.spectra = {}
        self.contours = {}
        self.model = bank["phrase_model"]
        if mode := self.model.get("protect_noise"):
            if mode not in ("hold","centre") or not self.model.get("word_clock"):
                raise ValueError("Noise protection needs word timing and hold or centre mode")
        if clock := self.model.get("word_clock"):
            if not 0<clock<=1 or not self.model.get("pitch_feedback"):
                raise ValueError("Word clock requires pitch feedback and depth in (0,1]")
        self.stress = None
        if (self.model.get("accent") or self.model.get("context_pitch") or self.model.get("focus_ms")
                or self.model.get("stress_clock")
                or self.model.get("breath",{}).get("context_levels")):
            from inference.frontend.lexical_stress import load
            self.stress = load(directory/"stress.dict")

    def flank(self, unit, entering):
        key = unit["file"], entering
        if key not in self.spectra:
            offset = round(.014*RATE)
            at = unit["start"]+offset if entering else unit["stop"]-offset
            self.spectra[key] = self.analyse_flank(self.analysis_pcm(key[0]),at)
        return self.spectra[key]

    def analyse_flank(self,samples,at):
        pcm = np.asarray(samples,float)/32768
        signal = resample_poly(pcm, ANALYSIS_RATE, RATE,window=self.analysis_filter)
        indices = round(at*ANALYSIS_RATE/RATE)+np.arange(FRAME)-FRAME//2
        window = signal[indices.clip(0,len(signal)-1)]*self.analysis_window
        spectrum = np.abs(np.fft.rfft(window,n=512)/(FRAME/2))**2
        return 10*np.log10(np.maximum(1e-9,self.weights@spectrum))

    def exit_gap(self,unit,right,length):
        """Predict the spectrum before Note Off on the actual repeated waveform."""
        from experiments.archive.vowel_loop import extend
        stop = unit["start"]+length
        samples = extend(self.analysis_pcm(unit["file"]),unit["loop"],stop)
        outgoing = self.analyse_flank(samples,stop-round(.014*RATE))
        return np.std(outgoing-self.flank(right,True))

    def gap(self, left, right):
        return np.std(self.flank(left,False)-self.flank(right,True))

    def flank_cost(self,left,right):
        """Prefer joins between similar vowel spectra in the prepared PCM."""
        if (left["phones"][-1][0] not in VOWELS or
                left["phones"][-1]!=right["phones"][0] or
                (left["track"]==right["track"] and left["source_stop"]==right["source_start"])):
            return 0.
        return self.model["flank_weight"]*max(0.,self.gap(left,right)-4.5)

    def nucleus_length(self,unit,deficit):
        span = unit["stop"]-unit["start"]
        if "loop" not in unit:
            return span
        minimum = span
        if gate_ms := self.model.get("short_gate_ms"):
            minimum = min(span,round(gate_ms*.001*RATE))
        return min(span+round(.075*RATE),max(minimum,round(deficit)))

    def local_gate(self, unit, deficit, missing, multisyllabic, *, final=False):
        """Limit the share of a word deficit assigned to one held vowel."""
        length = self.nucleus_length(unit,deficit)
        field = "local_gate_weight" if multisyllabic else "single_gate_weight"
        weight = self.model.get(field,0.)
        if final and multisyllabic:
            weight = self.model.get("final_gate_weight", weight)
        if final and not multisyllabic and self.model.get("keep_final_gate"):
            return length
        if not weight or "loop" not in unit:
            return length
        if not 0 <= weight <= 1:
            raise ValueError("Expected a local gate weight between zero and one")
        # Keep at least 28 ms for entry and release. Allow a small share of
        # the time missing from neighbouring consonants in the same syllable.
        local = max(.028*RATE, missing+.012*RATE)
        return round(length-weight*max(0,length-local))

    def residual_gate(self, unit, length, deficit):
        """Recover part of a word shortfall using an already selected vowel."""
        weight = self.model.get("residual_gate", 0.)
        if not 0 <= weight <= 1:
            raise ValueError("Expected residual gate weight between zero and one")
        if not weight or "loop" not in unit:
            return length
        # The source plan already allows for pitch bends and neighbouring
        # transitions. Leave 30 ms of slack and cap extra hold at 60 ms.
        residual = max(0., deficit - length - .030*RATE)
        return length + round(min(.060*RATE, weight*residual))

    def insertion_cost(self, left, unit, right, deficit):
        first, last = self.gap(left,unit), self.gap(unit,right)
        spectral = .65*(first+last-self.gap(left,right)-5)+2*max(0,max(first,last)-7.5)
        length = unit["stop"]-unit["start"]
        if "loop" in unit and self.model.get("short_gate_ms"):
            length = min(length,max(deficit,self.model["short_gate_ms"]*.001*RATE))
        return (spectral+edge(left,unit)+edge(unit,right)-.55*edge(left,right)
                + max(0,(length-deficit)/(.011*RATE))
                + max(0,(min(.08*RATE,deficit)-length)/(.024*RATE)))

    def split_pair(self, labels, goal, offset, boundaries, before, after):
        """Expose adjacent vowel centres when no two-piece rendering fits."""
        from itertools import product

        if (len(labels) != 4 or not all(p[0] in VOWELS for p in labels[1:3])
                or not any(p in self.nuclei for p in labels[1:3])
                or any(i in boundaries for i in range(offset, offset+3))):
            return None
        options = [[u for u in self.transitions.get(labels[k:k+2], ())
                    if matches_words(u, offset+k, boundaries)] for k in range(3)]
        best = self.model["pair_join_limit"]
        winner = None
        for parts in product(*options):
            a, b, c = parts
            if not (a["pitch_end"] and b["pitch_start"] and b["pitch_end"] and c["pitch_start"]):
                continue
            if len({u["key"] for u in parts}) != 3:
                continue
            missing = (goal-sum(u["stop"]-u["start"] for u in parts))/RATE
            if not .030 <= missing <= .250:
                continue
            costs = [edge(x,y)+.32*self.gap(x,y) for x,y in ((a,b),(b,c))]
            rank = max(costs)+.25*min(costs)
            if before:
                rank += .25*edge(before,a)
            if after:
                rank += .25*edge(c,after)
            if rank < best:
                best, winner = rank, parts
        return winner

    def open_vowels(self, sequence, durations, threshold, boundaries=(), *, first=0):
        """Expose a short internal vowel only when both replacement halves exist."""
        result = []
        offset = 0
        for j,(unit,fallback) in enumerate(sequence):
            labels = tuple(unit["phones"])
            end = offset+len(labels)-1
            goal = sum(durations[offset:end+1])-.5*(durations[offset]+durations[end])
            actual = unit["stop"]-unit["start"]
            winner = None
            if offset>=first and len(labels)>2 and goal-actual > threshold*RATE/1000:
                best = 9.
                for k,label in enumerate(labels[1:-1],1):
                    if any(offset<j and j+1<end and offset+k in (j,j+1) for j in boundaries):
                        continue
                    if label not in self.nuclei or durations[offset+k]<.075*RATE:
                        continue
                    for left in self.transitions.get(labels[:k+1],()):
                        if not left["pitch_end"] or not matches_words(left,offset,boundaries):
                            continue
                        for right in self.transitions.get(labels[k:],()):
                            if (not right["pitch_start"] or left["key"]==right["key"]
                                    or not matches_words(right,offset+k,boundaries)):
                                continue
                            length = left["stop"]-left["start"]+right["stop"]-right["start"]
                            if length > goal+.018*RATE:
                                continue
                            rank = edge(left,right)+.32*self.gap(left,right)
                            rank += abs(goal-length-.055*RATE)/(.060*RATE)
                            if result:
                                rank += .5*edge(result[-1][0],left)
                            if j+1<len(sequence):
                                rank += .5*edge(right,sequence[j+1][0])
                            if rank<best:
                                winner = left,right
                                best = rank
                if not winner and self.model.get("pair_join_limit") and not fallback:
                    winner = self.split_pair(labels, goal, offset, boundaries,
                                             result[-1][0] if result else None,
                                             sequence[j+1][0] if j+1<len(sequence) else None)
            if winner:
                result.extend((part,False) for part in winner)
            else:
                result.append((unit,fallback))
            # Both halves of a fallback jointly advance one phone.
            if not fallback or labels[0]==SILENCE:
                offset = end
        return result

    def sustain_penalty(self, unit, target):
        """Prefer a held vowel that needs little wheel movement at Note On."""
        depth = self.model.get("sustain_pitch_weight",0.)
        if not depth or not target or not unit.get("loop"):
            return 0.
        if not np.isfinite(depth) or depth<0:
            raise ValueError("Invalid sustain pitch weight")
        # The biased catalogue allows 45 cents either way at each attack.
        margin = .45 if self.detune==96 else 0.
        steps = [abs(12*np.log2(target/unit[k])) for k in ("pitch_start","pitch_end")]
        return depth*sum(max(0.,value-margin) for value in steps)/2

    def transition_hold(self, unit, deficit):
        """Budget extra source frames after allowing for the existing loop tail."""
        extra = min(round(.105*RATE), round(deficit))
        if repeats := self.model.get("transition_repeats"):
            if not isinstance(repeats, int) or repeats < 1:
                raise ValueError("Expected a positive transition repeat count")
            start, end = unit["loop"]
            extra = min(extra, end + repeats*(end-start) - unit["stop"])
        return max(0, extra)

    def lengthen(self, sequence, phones, durations, words, goals=None):
        if threshold := self.model.get("open_vowel_ms"):
            boundaries = [b for _,b,_ in words[:-1]] if self.model.get("link_weight") else ()
            sequence = self.open_vowels(sequence,durations,threshold,boundaries)
        if self.releases:
            from experiments.archive.stop_usage import positions
            sequence = list(sequence)
            for j in positions(sequence,words,self.aspirated):
                labels = tuple(sequence[j][0]["phones"])
                if labels in self.releases:
                    sequence[j] = self.releases[labels],False
        # Allocate each recorded interval between its two adjacent phones.
        measured = np.zeros(len(phones))
        joins = {}
        index = 0
        for j,(unit,fallback) in enumerate(sequence):
            if fallback and unit["phones"][0]==SILENCE:
                index += 1
                measured[index] += unit["stop"]-unit["start"]
                continue
            if index:
                joins[index] = j
            if fallback:
                measured[index] += unit["stop"]-unit["start"]
                continue
            marks = [0,*unit.get("anchors",[]),unit["stop"]-unit["start"]]
            if len(marks) != len(unit["phones"]):
                return sequence
            for j_span,span in enumerate(np.diff(marks)):
                fraction = (unit["fractions"][j_span] if "fractions" in unit else
                            durations[index]/(durations[index]+durations[index+1]))
                measured[index] += fraction*span
                measured[index+1] += (1-fraction)*span
                index += 1
        inserts = {}
        sustained = {}
        duration_scale = self.model.get("duration_scale",1.1)
        for start,last,_ in words:
            target = sum(durations[start:last+1])
            deficit = duration_scale*target-measured[start:last+1].sum()
            count = last-start+1
            multisyllabic = sum(p[0] in VOWELS for p in phones[start:last+1]) > 1
            if deficit <= .026*RATE or (count < 3 and target <= .19*RATE):
                continue
            pending = None
            if self.model.get("sustain_transitions"):
                options = [i for i in range(start,last+1) if i in joins and
                           sequence[joins[i]-1][0].get("loop") and
                           (count<=3 or phones[i] not in ("ə","ɪ"))]
                if options:
                    i = max(options,key=lambda i:durations[i])
                    at = joins[i]-1
                    extra = self.transition_hold(sequence[at][0], deficit)
                    if not self.model.get("transition_repeats") or extra >= deficit-.010*RATE:
                        sustained[at] = extra
                        continue
                    # For long holds prefer a dedicated vowel when both joins fit.
                    if extra:
                        pending = at, extra
            # At a phrase ending, favor a locally short vowel over a cheaper
            # insertion into a vowel that already meets its duration target.
            weight = self.model.get("final_vowel_weight",0.) if last==len(phones)-2 else 0.
            tail = self.model.get("final_hold") if multisyllabic and last==len(phones)-2 else None
            if tail:
                from experiments.archive.final_hold import bonus
                last_vowel = max(i for i in range(start,last+1) if phones[i][0] in VOWELS)
            best = 6
            winner = None
            for i in range(start,last+1):
                if i not in joins:
                    continue
                missing = durations[i]-measured[i]
                if phones[i] in ("ə","ɪ") and count>3 and not (weight and missing>.025*RATE):
                    continue
                j = joins[i]
                left,right = sequence[j-1][0],sequence[j][0]
                if not left["pitch_end"] or not right["pitch_start"]:
                    continue
                for unit in self.nuclei.get(phones[i],()):
                    cost = self.insertion_cost(left,unit,right,deficit)
                    if weight:
                        # Penalize the excess added to this vowel in 25 ms steps.
                        added = self.nucleus_length(unit,deficit)
                        cost += weight*max(0,added-max(0,missing))/(.025*RATE)
                    if "loop" in unit and self.model.get("exit_weight"):
                        length = self.local_gate(unit,deficit,missing,multisyllabic,final=last==len(phones)-2)
                        length = self.residual_gate(unit,length,deficit)
                        old = self.gap(unit,right)
                        new = self.exit_gap(unit,right,length)
                        first = self.gap(left,unit)
                        correction = .65*(new-old)+2*(max(7.5,first,new)-max(7.5,first,old))
                        cost += self.model["exit_weight"]*correction
                    if cost >= 6:
                        continue
                    # Rank only eligible joins, keeping the original admission
                    # threshold independent of the requested vocal register.
                    if goals is not None:
                        cost += self.sustain_penalty(unit,goals[i])
                    if tail and i==last_vowel:
                        added = self.local_gate(unit,deficit,missing,True,final=True)
                        cost -= bonus(tail,phones[i],measured[i],self.residual_gate(unit,added,deficit))
                    if winner is None or cost < best:
                        best, winner = cost, (j,unit,missing)
            if winner:
                u = winner[1]
                if "loop" in u:
                    span = u["stop"]-u["start"]
                    length = self.local_gate(u,deficit,winner[2],multisyllabic,final=last==len(phones)-2)
                    if not multisyllabic and "gate_margin_ms" in self.model:
                        original = self.nucleus_length(u,deficit)
                        u = dict(u,gate_reduction=original-length)
                        length = original
                    extra = self.residual_gate(u,length,deficit)-span
                    u = dict(u,stop=u["stop"]+extra,frames=u["frames"]+extra)
                inserts[winner[0]] = u
            elif pending is not None:
                sustained[pending[0]] = pending[1]
        result = []
        for i,item in enumerate(sequence):
            if i in inserts:
                result.append((inserts[i],False))
            if i in sustained:
                u,fallback = item
                extra = sustained[i]
                item = dict(u,stop=u["stop"]+extra,frames=u["frames"]+extra),fallback
            result.append(item)
        return result

    def targets(self, text, previous_mark="."):
        span = self.model.get("pitch_span",1.)
        for word,hz in predict(text,self.model,previous_mark):
            yield word,CENTER_HZ*(hz/CENTER_HZ)**span

    def source_lengths(self,durations,words,targets,phones=None):
        """Budget source frames for bends and sustained words inside a clause."""
        depth = self.model.get("bend_timing",0.)
        lift = self.model.get("high_word_ms",0.)
        interior = self.model.get("interior_ms",0.)
        if not np.isfinite(interior) or not 0<=interior<=80:
            raise ValueError("Expected an interior timing allowance of 0 to 80 ms")
        redirect = self.model.get("interior_consonants",0.)
        if redirect and (not 0<=redirect<=1 or phones is None or len(phones)!=len(durations)):
            raise ValueError("Expected aligned phones and a consonant share in [0,1]")
        if not (depth or lift or interior):
            return durations
        if not 0<=depth<=1:
            raise ValueError("Expected bend timing compensation between zero and one")
        if not np.isfinite(lift) or lift<0:
            raise ValueError("Expected a finite nonnegative duration lift")
        result = list(durations)
        for (start,last,word),(label,hz) in zip(words,targets,strict=True):
            if word!=label:
                raise ValueError("Timing prediction and pronunciation disagree")
            steps = np.clip(12*np.log2(hz/CENTER_HZ),-self.bend_range,self.bend_range)
            rate = increment(float(steps))/PHASE_ONE
            scale = 1+depth*(rate-1)
            if lift:
                # Preserve low-register durations. Request extra time gradually
                # over the first two semitones and cap the change on short words.
                scale = max(1.,scale)
                extra = lift*.001*RATE*min(1.,max(0.,steps/2))
                scale += min(.20,extra/sum(durations[start:last+1]))
            recipients = []
            if interior and last != words[-1][1]:
                # Leave short weak forms alone. Fade in over 160 to 260 ms
                # and bound the extra source demand on longer content words.
                span = sum(durations[start:last+1])
                weight = min(1.,max(0.,(span/RATE-.160)/.100))
                allowance = min(.20*span,interior*.001*RATE*weight)
                if redirect:
                    # Give weak vowels and consonants room before extending stressed vowels.
                    recipients = [i for i in range(start,last+1)
                                  if phones[i]=="ə" or phones[i][0] not in VOWELS]
                if recipients:
                    bonus = min(round(allowance*redirect/len(recipients)),round(.020*RATE))
                    allowance -= bonus*len(recipients)
                scale += allowance/span
            for i in range(start,last+1):
                result[i] = max(1,round(durations[i]*scale))
            for i in recipients:
                result[i] += bonus
        return result

    def annotate(self, sequence, phones, durations, words, predictions, planned=None, *, repeat_ms=None):
        goal = [0.]
        for start,last,word in words:
            label,value = next(predictions)
            if label != word:
                raise ValueError("Pitch prediction and pronunciation disagree")
            goal.extend([value]*(last-start+1))
        goal.append(0.)
        index = 0
        if allowance := self.model.get("focus_ms"):
            from experiments.archive.focus_duration import focus_lengths
            durations = focus_lengths(phones, durations, words, self.stress, allowance)
        sequence = self.lengthen(sequence,phones,durations,words,goal)
        if weight := self.model.get("syllable_recovery"):
            from experiments.archive.syllable_time import recover
            sequence = recover(self,sequence,phones,words,
                               planned if planned is not None else durations,goal,weight)
        if "gate_margin_ms" in self.model:
            from experiments.archive.word_clock import trim_gates
            sequence = trim_gates(sequence,words,planned if planned is not None else durations,
                                  self.model["gate_margin_ms"])
        if repeat_ms is not None:
            from experiments.archive.boundary_time import limit_repeats
            sequence = limit_repeats(sequence,words[-1][0],repeat_ms)
        if limit := self.model.get("held_take_ms"):
            from experiments.archive.held_takes import collapse
            sequence = collapse(sequence,words,self.held_takes,limit)
        profiles = self.model.get("vowel_shapes",{})
        energy = self.model.get("breath",{}).get("vowels")
        if profiles or energy:
            from experiments.archive.vowel_pitch import shape_events
            direction = None
            if model := self.model.get("vowel_direction"):
                from experiments.archive.vowel_direction import predict
                direction = predict(model,words,phones,planned if planned is not None else durations,
                                    [goal[a] for a,_,_ in words],self.stress)
            sequence = shape_events(sequence,phones,durations,words,profiles,energy,
                                    self.model.get("accent"),self.stress,
                                    self.model.get("breath",{}).get("context_levels"),
                                    self.model.get("context_pitch"),self.model.get("long_slope",0.),
                                    self.model.get("slope_onset_ms",85),direction,
                                    self.model.get("direction_blend",1.))
        if register := self.model.get("vowel_register"):
            from experiments.archive.vowel_register import adjust
            goal = adjust(register,words,phones,planned if planned is not None else durations,
                          goal,self.stress)
        for unit,fallback in sequence:
            if fallback:
                if unit["phones"][0] == SILENCE:
                    values = [0.,goal[index+1]]
                    index += 1
                else:
                    values = [goal[index],0.]
            elif unit.get("nucleus"):
                values = [goal[index]]*2
            else:
                stop = index+len(unit["phones"])-1
                values = goal[index:stop+1]
                index = stop
            yield unit,fallback,values
        if index != len(phones)-1:
            raise ValueError("Pitch targets require matching phone spans")

    def contour(self, file):
        if file not in self.contours:
            signal = np.asarray(self.analysis_pcm(file))
            half = round(.015*RATE)-2
            times = np.arange(half,len(signal)-half,round(.008*RATE))
            hz = sampled_pitch(signal,times)
            valid = (hz >= 130) & (hz <= 335)
            self.contours[file] = times[valid],hz[valid]
        return self.contours[file]

    def melody(self,events,times):
        """Interpolate the text register and vowel movement across note boundaries."""
        register = np.zeros(len(times))
        gesture = np.zeros(len(times))
        for event in events:
            unit = self.units[event["file"]]
            start,stop = unit["start"],event["stop"]
            marks = np.array([start,*[start+p for p in unit.get("anchors",[])],stop])
            values = np.asarray(event["pitch_targets"])
            active = values>0
            if not active.any():
                continue
            first,last = np.searchsorted(times,event["at"]+np.array([start,stop]))
            local = times[first:last]-event["at"]
            register[first:last] = np.interp(local,marks[active],1200*np.log2(values[active]/CENTER_HZ))
            if "pitch_shape" in event:
                gesture[first:last] = np.interp(local,*event["pitch_shape"])
        return gaussian_filter1d(register,.038*RATE/HOP),gaussian_filter1d(gesture,.010*RATE/HOP)

    def initial_wheel(self, score):
        times = np.arange(0,score["frames"]+HOP,HOP)
        curve = np.zeros(len(times))
        for event in score["events"]:
            unit = self.units[event["file"]]
            start,stop = unit["start"],event["stop"]
            marks = np.array([start,*[start+p for p in unit.get("anchors",[])],stop])
            values = np.asarray(event["pitch_targets"])
            active = values > 0
            positions,hz = self.contour(event["file"])
            if not active.any() or not len(hz):
                continue
            goal = np.interp(positions,marks[active],values[active])
            change = np.clip(1200*np.log2(goal/hz),-310,310)
            lo = max(start,positions[0]-MARGIN)
            hi = stop if "loop" in unit else min(stop,positions[-1]+MARGIN)
            i,j = np.searchsorted(times,event["at"]+np.array([lo,hi]))
            local = times[i:j]-event["at"]
            curve[i:j] = np.interp(local,positions,change)
            if "pitch_shape" in event:
                curve[i:j] += self.model.get("shape_depth",1.)*np.interp(local,*event["pitch_shape"])
        # Smooth in cents and allow some of the original performance through.
        strength = self.model.get("pitch_strength",.9)
        raw = gaussian_filter1d(curve,2.7)*strength*WHEEL_CENTER/(100*self.bend_range)
        register_target = None
        span = self.model.get("register_target")
        if span or "register_gain" in self.model:
            register,gesture = self.melody(score["events"],times)
            if span:
                register_target = span*register+gesture
        if "register_gain" in self.model:
            # Restore only the part of the predicted expression attenuated by
            # the global pitch correction. Keep the recorded voice contribution.
            extra = (self.model["register_gain"]-strength)*register
            extra += (self.model.get("gesture_gain",strength)-strength)*gesture
            raw += extra*WHEEL_CENTER/(100*self.bend_range)
        bends = np.rint(np.clip(raw,-WHEEL_CENTER,WHEEL_CENTER-1)).astype(int)
        target_bends = bends.copy()
        center_onsets(bends,HOP,score["events"],self.detune,self.bend_range,
                      self.model.get("glide_ms",0))
        bends[-1] = 0
        return times,bends,target_bends,register_target

    def compile(self,score):
        times,bends,target_bends,register_target = self.initial_wheel(score)
        notes = note_messages(score)
        feedback = self.model.get("pitch_feedback",0.)
        for trial in range(2 if feedback else 1):
            if slew := self.model.get("wheel_cents_per_ms"):
                limit_wheel(bends,HOP,self.bend_range,slew)
            # Keep recorded join anchors aligned as the wheel changes playback speed.
            rates = np.array([increment(int(v)*self.bend_range/WHEEL_CENTER) for v in bends])/PHASE_ONE
            warp = np.r_[0,np.cumsum(np.diff(times)/rates[:-1])]

            def frame(t):
                return round(np.interp(t,times,warp))

            messages = [(frame(t),list(msg)) for t,msg in notes]
            # Each bend is already on a knot of the source-to-output time map.
            changes = np.flatnonzero(np.diff(bends,prepend=0))
            stamps = np.rint(warp[changes]).astype(int).tolist()
            for stamp,value in zip(stamps,(bends[changes]+WHEEL_CENTER).tolist(),strict=True):
                messages.append((stamp,[0xe0|CHANNEL,value&127,value>>7]))
            score["messages"] = sorted(messages,key=lambda item:item[0])
            if depth := self.model.get("phase_weight"):
                from experiments.archive.join_phase import align
                align(score,self,depth,load=self.load)
            if feedback and trial==0:
                from experiments.archive.pitch_feedback import correction, smooth_voice
                delta,pitch,high = correction(self,score,warp,HOP,register_target,
                                         self.model.get("register_weight",1.))
                initial = bends
                adjusted = target_bends+feedback*delta*WHEEL_CENTER/(100*self.bend_range)
                bends = np.rint(np.clip(adjusted,-WHEEL_CENTER,WHEEL_CENTER-1)).astype(int)
                center_onsets(bends,HOP,score["events"],self.detune,self.bend_range,
                              self.model.get("glide_ms",0))
                bends[-1] = 0
                turns = self.model.get("turn_smoothing")
                if weight := turns or self.model.get("voice_smoothing"):
                    from experiments.archive.sample_onsets import guard_limits
                    limits = guard_limits(len(bends),HOP,score["events"],self.detune,self.bend_range)
                    scale = 100*self.bend_range/WHEEL_CENTER
                    from experiments.archive.pitch_feedback import smooth_turns
                    args = pitch,initial*scale,bends*scale,limits*scale,weight
                    if turns:
                        fitted = smooth_turns(*args,self.model.get("wheel_damping",0.),
                                              self.model.get("glide_gain",0.),
                                              self.model.get("wheel_inertia",0.))
                    else:
                        fitted = smooth_voice(*args)
                    bends = np.rint(fitted/scale).astype(int)
                residual = self.model.get("wheel_residual")
                capture = getattr(self,"observe_wheel",None)
                if residual or capture:
                    from experiments.archive.wheel_residual import correct
                    correct(self,score,times,initial,bends,pitch,residual,capture)
                if depth := self.model.get("word_clock"):
                    from experiments.archive.word_clock import correct
                    correct(bends,pitch,score["events"],HOP,self.detune,self.bend_range,depth,
                            high,self.model.get("protect_noise")=="centre")
        preview = None
        if "breath" in self.model:
            from experiments.archive.breath import articulate
            preview = articulate(score,self,frame)
        if mode := self.model.get("stop_join"):
            if mode=="slots" and not self.model.get("din_schedule"):
                raise ValueError("Stop slots require serial scheduling")
            from experiments.archive.stop_join import shape as shape_join
            shape_join(score,preview,frame,mode)
        if controls := self.model.get("stop_controls"):
            from experiments.archive.stop_control import shape
            if not self.parallel_bp12 or self.model.get("balance_depth"):
                raise ValueError("Release gestures require a dedicated parallel BP12")
            shape(score,controls,frame)
        if depth := self.model.get("balance_depth"):
            from experiments.archive.speech_filter import adaptive_messages, balance_messages
            if self.model.get("filter_vowels"):
                controls = list(adaptive_messages(score,self,frame,depth))
            else:
                controls = list(balance_messages(score,self,frame,depth,preview))
            score["messages"] = sorted(controls+score["messages"],key=lambda item:item[0])
        if self.model.get("phrased_air"):
            from experiments.archive.inhalation import shape_air
            shape_air(score,frame)
        score["advance"] = frame(score["advance"])
        score["frames"] = max(frame(score["frames"]),score["messages"][-1][0]+1)
