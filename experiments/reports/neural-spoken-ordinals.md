# English ordinals in playback

The [voiced spectrum comparison](neural-voiced-spectrum.md) exposed a
numeric suffix spoken as letters. In new text I heard “one two T H”
and “two three R D” in “We moved the concert from the 12th to the 23rd.”
The installed reader now says “twelfth” and “twenty third”.

Expand standalone ordinals with matching English suffixes up to twelve
digits, including comma-grouped numbers and British “and”. Apply this
to complete CLI windows including buffered context and to batch prediction.
Plain integers, identifiers and invalid suffixes retain their prior handling.
The corpus tokenizer and its frozen word indices stay unchanged. Research
callers using the low-level stream can supply `normalize=expand_ordinals`
when their word clock uses the expanded text. Historical panel scores
remain measurements of the earlier printed tokens.

The installed dictionary and checkpoint also reduce the final consonant
of fifth, ninth, tenth and twelfth to a stop. Repair the four observed
phone sequences when the clause model supports the dental fricative.
This applies to spelled words too. In listening to the concert sentence
and “On the fifth, the ninth and the tenth of July”, I heard softer final
consonants, particularly on “ninth”. The end of “fifth” is still subtle.
The two control readings “The twentieth caller gets a free ticket” and
“She finished eighth in the race” retained their earlier pronunciation.
These were open comparisons on short examples.

On CPU the numeric and spelled versions below produced identical WAV bytes
within each mode. Streaming retained more trailing silence. I heard the
two ordinals correctly in both. No checkpoint or training data changed.

~~~sh
. local/env.sh
export CUDA_VISIBLE_DEVICES=''
r=local/spoken-ordinals
mkdir -p "$r"
written="The 31st guest arrived on the 8th of May."
words="The thirty first guest arrived on the eighth of May."
python cori.py neural "$written" -o "$r/batch-written.wav"
python cori.py neural "$words" -o "$r/batch-words.wav"
printf '%s' "$written" | python cori.py neural --stream -o "$r/stream-written.wav"
printf '%s' "$words" | python cori.py neural --stream -o "$r/stream-words.wav"
cmp "$r/batch-written.wav" "$r/batch-words.wav"
cmp "$r/stream-written.wav" "$r/stream-words.wav"
~~~
