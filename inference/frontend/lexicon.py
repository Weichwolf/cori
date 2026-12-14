# SPDX-License-Identifier: GPL-3.0-only
"""Load pronunciation data and resolve words with the British English phonemizer."""

import re
import shutil
import subprocess

from inference.frontend.text import SILENCE, WORD, chunks, phone


PUNCTUATION = re.compile(r"[.!?;,:]+")


TITLE_BEFORE_PERIOD = re.compile(r"\b(?:dr|mr|mrs|ms|prof|st)$",re.IGNORECASE)


TITLE_PERIOD = re.compile(r"\b(dr|mr|mrs|ms|prof|st)\.")


# Keep the PRICE diphthong intact in "fire" and related forms. The reader
# maps aɪ to its trained aj label before appending the schwa.
PHONE_SEQUENCES = {
    "iə": ("i", "ə"), "ʊə": ("ʊ", "ə"), "eə": ("ɛ", "ə"), "aɪə": ("aɪ", "ə"),
}


def read_lexicon(path, *, aspirated=None):
    from inference.frontend.labial import Pronunciations
    from inference.frontend.reader_ties import READINGS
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
        if word in READINGS and weight == weights.get(word) and (lexicon[word], labels) == READINGS[word]:
            lexicon.reader_ties[word] = READINGS[word]
        if labels and weight > weights.get(word, -1):
            lexicon.reader_ties.pop(word, None)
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
        from inference.frontend.word_forms import Lexicon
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
