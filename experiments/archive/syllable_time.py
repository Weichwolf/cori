# SPDX-License-Identifier: GPL-3.0-only
"""Spend a remaining whole-word deficit at suitable stressed vowel boundaries."""

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS
from experiments.archive.word_clock import intervals, mark_words


def spans(sequence,words,targets):
    events = []
    clock = offset = 0
    joins = {}
    for j,(unit,fallback,_) in enumerate(mark_words(((u,f,None) for u,f in sequence),words,targets)):
        origin = clock-unit["start"]
        events.append(dict(unit,at=origin))
        clock = origin+unit["stop"]
        if unit.get("nucleus"):
            joins[offset] = j
        elif not fallback:
            joins.setdefault(offset,j)
            offset += len(unit["phones"])-1
        elif unit["phones"][0]==SILENCE:
            offset += 1
    return joins,intervals(events)


def recover(expression, sequence, phones, words, targets, goals, depth):
    if not 0<depth<=1:
        raise ValueError("Invalid syllable recovery depth")
    joins,windows = spans(sequence,words,targets)
    result = list(sequence)
    added = {}
    for (a,b,word),(first,last,goal) in zip(words,windows,strict=True):
        vowels = [i for i in range(a,b+1) if phones[i][0] in VOWELS]
        room = round(depth*(goal-(last-first)-.012*RATE))
        if len(vowels)<2 or room<.024*RATE:
            continue
        stress = (expression.stress or {}).get((word,len(vowels)))
        choices = []
        for rank,i in enumerate(vowels):
            j = joins.get(i)
            if not j or sequence[j][1] or sequence[j-1][1]:
                continue
            unit = sequence[j][0]
            primary = rank==stress
            if phones[i] in ("ɪ","ə") and not primary:
                continue
            maximum = min(round(.115*RATE),round(targets[i]*(1.1 if primary else .7)))
            if unit.get("nucleus"):
                current = unit["stop"]-unit["start"]
                room_here = min(maximum-current,round(.060*RATE))
                if room_here>=.012*RATE:
                    choices.append((0 if primary else 2.5,j,room_here,unit,True))
                continue
            if room<.033*RATE:
                continue
            left = sequence[j-1][0]
            if not left["pitch_end"] or not unit["pitch_start"]:
                continue
            for held in expression.nuclei.get(phones[i],()):
                if not held.get("loop"):
                    continue
                cost = expression.insertion_cost(left,held,unit,min(room,maximum))
                if cost>=6:
                    continue
                score = cost+expression.sustain_penalty(held,goals[i])+(0 if primary else 3)
                choices.append((score,j,maximum,held,False))
        used = set()
        for _,j,limit,unit,existing in sorted(choices,key=lambda x:x[0]):
            if j in used or len(used)>=2:
                continue
            extra = min(room,limit)
            if extra<(.012 if existing else .033)*RATE:
                continue
            change = extra if existing else extra-(unit["stop"]-unit["start"])
            adjusted = dict(unit,stop=unit["stop"]+change,frames=unit["frames"]+change)
            if existing:
                result[j] = adjusted,False
            else:
                added[j] = adjusted,False
            used.add(j)
            room -= extra
    for j in sorted(added,reverse=True):
        result.insert(j,added[j])
    return result
