# Stem vowels and medial r in the UK reader

The [reader comparison](neural-reader-comparison.md) flagged “patented”
and “rural”. I checked the alignment lexicon against the local British
phonemizer and the Cambridge UK entries for
[patented](https://dictionary.cambridge.org/pronunciation/english/patented)
and [rural](https://dictionary.cambridge.org/pronunciation/english/rural).
The former had a reduced initial vowel and a full second vowel, in
conflict with the dictionary's own preferred “patent”. None of the
three “rural” entries retained the second r.

I inspected further past forms ending in /ɪd/ with an unexpected early
schwa and words ending in -ral missing an r. Some stem changes are
appropriate, for example between the noun “contract” and “contracted”.
The [reviewed list](../../inference/frontend/reader_entries.py) only
covers the 20 words tested here. Existing variants and contextual
choices win, and every replacement requires the exact normalized
source and complete destination vocabulary. No alignment data,
checkpoint, frozen reading or previously shipped bundle changed.

## Hearing and verification

I listened to paired new sentences with the default model. “Patented”
now keeps the stressed vowel of “patent”. “Faceted” previously sounded
like “fuh-seated” and “facets” began like “face”. Both now match “facet”.
The old “rural school” sounded like “rawl school”, and “mural” came
close to “mall”. I compared two variants of rural, mural, neural and
plural with both readers. Both restored the audible r. The shorter
/ʊɹəl/ sequence sounded clear and preserves two vowel positions in the
reader's stress features. The longer /ʊəɹəl/ has three there, even
though the first two phones represent a single diphthong in UK IPA.

“General”, “liberal” and “mineral” had lost much of the last two
syllables. “Spiral”, “cathedral” and “spectral” were clearer after the
change. “Coral” previously sounded close to “coal”, “viral” to “vile”
and “oral” to “all”. Differences in “central”, “floral”, “moral” and
“immoral” were smaller. I heard no obvious new clicks or loops. These
were open listening checks on fresh text. They do not measure voice
identity or dialogue expression. No original audio was used for fitting
or selection.

## Reproduction

Use both locally installed readers. The comparison forces the original
entries through the variant interface for the baseline and checks that
ordinary streaming reproduces explicitly entered corrected phones.
Each of the 14 sentences must change in both readers.

~~~sh
. local/env.sh
python -m experiments.evaluation.reader_entries local/lexical-stress/replay
CUDA_VISIBLE_DEVICES='' python cori.py neural-fast "The general took a spiral staircase to the rural library." -o local/lexical-stress/cpu.wav
python -m unittest discover -s tests -t .
~~~
