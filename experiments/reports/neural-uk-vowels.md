# Preserving the vowel in unfamiliar words

The password example in the [sentence level study](neural-sentence-levels.md)
sounds like “ex-bay-ers”. The installed dictionary contains *expire* and
*expired* but lacks *expires*. British eSpeak NG 1.52.0 emits a single
`aɪə` token for the stressed vowel. All three IPA characters are valid
model labels, so the generic fallback silently chose three separate phones.

Split this token in the live phonemizer into `aɪ` and `ə`. The existing
reader maps the diphthong to `aj`, matching the dictionary sequence in
*fire*. This preserves explicit entries, trained weights and alignment
data. It also gives the same input features as separately emitted
`aɪ_ə` in both clause and plain modes.

As a proxy for unseen spellings, I sent the 46,075 alphabetic dictionary
keys matching `[a-z]+` through the unmodified phonemizer in sorted batches
of 250. Of 356 keys producing the combined token, 294 had adjacent
`aj ə` somewhere in the dictionary pronunciation. This is a coverage
check, with possible differences in syllabification and pronunciation.
These known words still use the dictionary.

## Listening

I listened to the installed neural model before and after the change
using short 24 kHz copies of the streamed output. I knew the order.

* The password expires at six.
* If the engine misfires again, turn it off.
* She rewires old lamps in her spare time.
* Both classifiers made the same mistake.

I preferred the new vowel in all four. The first two lose a conspicuous
extra vowel. “Rewires” flows more smoothly and the end of “classifiers”
is clearer. The prefix in “expires” still sounds strongly stressed.
The voice remains airy and the pause before “turn it off” sounds measured.
This small targeted comparison cannot establish general voice quality.

I also heard the corrected word in both CLI paths below. Batch and stream
produce different durations (2.17 and 2.71 seconds including trailing
silence). They use different generation paths. Feature equality in the
regression test compares pronunciations within each path.

~~~sh
. local/env.sh
r=local/uk-vowel-sequences
mkdir -p "$r"
python cori.py neural "The password expires at six." -o "$r/batch.wav"
printf 'The password expires at six.' | python cori.py neural --stream -o "$r/stream.wav"
python -m unittest tests.inference.test_uk_vowels
~~~
