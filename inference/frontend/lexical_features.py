# SPDX-License-Identifier: GPL-3.0-only
"""Text features shared by the clause and pause models."""

import re


GROUPS = tuple(set(row.split()) for row in (
    "a an the this that these those my your his her its our their some any every each no",
    "i we you he she it they one",
    "me us him her them myself yourself himself herself ourselves themselves",
    "who whom whose which what that where when how why",
    "and or nor but yet so for",
    "if as though although since because while until unless whether before after than",
    "of",
    "to",
    "in on at by for with from into upon without through between over under about against towards",
    "am is are was were be being been",
    "do does did have has had can could may might must ought shall should will would",
    "not very more most much only too never still also even",
))


SYLLABLE = re.compile("[aeiouy]+")


def lexical(word):
    flags = [int(word in group) for group in GROUPS]
    return [*flags,int(not any(flags)),int(word.endswith("ly")),int(word.endswith("ed")),
            int(word.endswith("ing")),int(word.endswith("s")),min(len(word),10)/5]


def features(words,i):
    left,right = words[:i],words[i:]
    syllables = [max(1,len(SYLLABLE.findall(w))) for w in words]
    a,b = sum(syllables[:i]),sum(syllables[i:])
    values = [1,min(a,20)/10,min(b,20)/10,min(a,b,15)/10,
              min(len(left),12)/6,min(len(right),12)/6,
              int(a>=12),int(b>=12),int(a<=4),int(b<=4)]
    for word in (left[-1],right[0],left[-2],right[1]):
        values.extend(lexical(word))
    return values
