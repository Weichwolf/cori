# Tied pronunciation weights in the British dictionary

The [dialogue listening check](neural-turn-register.md) raised a question
about “sin”. The local alignment dictionary gives /siːn/ and /sɪn/ equal
weight and the first wins. “Sins” and “sinful” both use the short vowel.
The live British phonemizer also gives the short vowel.

Review ties with one differing phone using the local dictionary, related
forms and the existing British English fallback. Keep a small explicit
list. Agreement alone can be misleading for words like “bow” and
“compress”, where the intended meaning matters. The reader now uses
the reviewed spoken form only when both exact entries tie for first
place, the original is still selected and the vocabulary supports the
alternative. Checkpoint and contextual selections take precedence.
Alignment entries and their weights remain unchanged. No new runtime
phonemizer call or training is needed. Previously frozen audio remains
an evaluation of the earlier frontend.

| Evidence | Updated words |
|---|---|
| Singular and plural | acre, champ, chaps, earths, fang, glen, nun, paintings, pens, pram, sin, swings |
| Other inflections | ache, blooming, boxed, loathe, posh, spoof |

The audit checks the selected phones for all 18 words through the
installed neural checkpoint. I also listened to CPU CLI WAVs from before
and after the change on six new prompts. “Seen” and “sin” were audibly
distinct after the change. The old “pens” sounded like “pins” and “ache”
like the letter H. I heard both contrasts corrected. “Nun”, “pram” and
“glen” sounded more natural together. The vowels in “acre” and “posh”
were clearer. The nasal ending in “swings” was audible but the change in
“paintings” was subtler. The difference in “blooming” was hard to judge.
These were open pronunciation checks. They do not establish a change
in speaker identity or expressive quality.

I also heard the pens/pins distinction in streaming. The same streamed
sentence with and without a trailing newline produced identical WAVs.
Batch output lasted 2.12 s and streaming 2.67 s with a longer quiet tail.
The two modes have separate timing paths.

~~~sh
. local/env.sh
export CUDA_VISIBLE_DEVICES=''
python -m experiments.evaluation.reader_ties
r=local/lexicon-vowels
mkdir -p "$r"
i=0
for text in 'Have you seen the film about sin?' 'She put the pens beside the pins.' \
    'The ache came back after an hour.' 'The nun pushed a pram through the glen.' \
    'The paintings showed an acre of blooming roses.' 'The posh hotel had swings in the garden.'
do
  python cori.py neural "$text" -o "$r/reading-$i.wav"
  i=$((i+1))
done
printf '%s' 'She put the pens beside the pins.' | python cori.py neural --stream -o "$r/pens-stream.wav"
~~~
