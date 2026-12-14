# SPDX-License-Identifier: GPL-3.0-only
"""Expand written English ordinals for playback, preserving corpus tokenization."""

import re


ORDINAL = re.compile(
    r"\b(?<!\d[.,])([0-9]{1,12}|[0-9]{1,3}(?:,[0-9]{3}){1,3})(st|nd|rd|th)\b",
    re.IGNORECASE,
)
SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred"))
IRREGULAR = {"one": "first", "two": "second", "three": "third", "five": "fifth",
             "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def cardinal(n):
    for scale, name in SCALES:
        if n >= scale:
            count, rest = divmod(n, scale)
            start = cardinal(count)+" "+name
            if not rest:
                return start
            return start+(" and " if rest < 100 else " ")+cardinal(rest)
    if n < 20:
        return SMALL[n]
    tens, unit = divmod(n, 10)
    return TENS[tens]+(" "+SMALL[unit] if unit else "")


def expand_ordinals(text):
    """Keep identifiers, bare numbers and mismatched suffixes on the existing path."""
    def replace(match):
        n = int(match[1].replace(",", ""))
        suffix = "th" if 11 <= n%100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n%10, "th")
        if match[2].lower() != suffix:
            return match[0]
        start, space, last = cardinal(n).rpartition(" ")
        ending = last[:-1]+"ieth" if last.endswith("y") else last+"th"
        return start+space+IRREGULAR.get(last, ending)

    return ORDINAL.sub(replace, text)
