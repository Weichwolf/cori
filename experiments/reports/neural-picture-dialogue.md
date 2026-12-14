# An independent dialogue book and the missing opening quotes

## Source and boundaries

Use Cori Samuel's [The Moving Picture Girls](https://archive.org/details/mpgs_0903_cs)
from LibriVox project 2433 and [Gutenberg 19171](https://www.gutenberg.org/ebooks/19171).
Reserve sections 21–25 and [20 printed paragraphs](../protocols/moving-pictures-development.json)
before processing audio. Use 801–820 for inventory and exclude 821–825
from fitting. Each original MP3 has an odd track tag from 01 to 49.
Require the tag 2n−1, filename, numbered title words, duration within
two seconds of catalogue time, sole reader 92, archive size and MD5.
Sections 8 and 9 have punctuation differences. Strip chapter titles,
front matter and advertisements after the end marker. Separate words
at runs of two or more hyphens.

A 30 s probe starting one minute into each inventory chapter had
median voiced fraction .439 and median chapter F0 211 Hz. I heard
ordinary voiced dialogue, a breath and a hesitant repeated “it's” in
chapter four. The book contains deliberate hesitation and hoarseness.
A text locator and forced aligner yielded 1,045 bounded clips, 2.820 h.
1,044 produced controls. 1,040 furnished 5,211 punctuation-bounded
clauses, yielding 2,340 eligible units of 4–60 words in the word
contour pipeline, 394 with a mixture of quoted and unquoted words.

## Recovering quotation state

The clip locator starts a transcript at the first word, which can drop
an opening quotation mark. It can also include the next clip's opening
mark at the end. Counting quotes starting from the clip can therefore
invert roles. Keep the original transcripts, times, lab files and audio.
Replay the stored inventory word anchors, checking every original string
and both cut times at 16 kHz resolution. Use the exact printed character
offset to recover straight-quote state, reset at blank lines and balance
each excerpt. Compare every printed word with an independent count from
the paragraph start. This assumes repeated opening quotes at paragraph
boundaries in continued speech. It cannot identify a speaker or repair
an error in the published punctuation.

| Inventory | Clips | Printed words verified | Reader words after normalization | Flags changed |
|---|---:|---:|---:|---:|
| Secret Agent |2028|57667|57672|19079|
| Seacole |1146|35413|35460|2097|
| Moving Picture Girls |1045|30263|30266|18798|

The new sidecar is dialogue.json. Historical runs using clips.json
still measure their original inputs. Among the new mixed units from
chapter remainders 0, 1 and 4 modulo five, the number of unquoted
“she” tokens rises from 1 to 21 and neutral reporting verbs from 10
to 64. Counts could change substantially even when the total number
of mixed units stays the same.

## Independent playback

Use the four unmodified [attribution readers](neural-turn-attribution.md)
trained before adding this book or restoring the catalogue flags.
Freeze all 80 readings and verify hashes before fetching any of the
five development recordings. Five paragraphs lacked a reliable endpoint
and two reference word grids differed. Compare 13 passages, 15 switches,
387 words and 2,331 shared voiced points. Only two switches enter a quote.

| Model | Switch MAE (cents) | Median pitch error (cents) | Mel (dB) | Duration (ms) |
|---|---:|---:|---:|---:|
| Parent |332.1|192.6|5.828|26.87|
| Role |248.6|187.3|5.825|26.87|
| Cue |200.9|180.0|5.773|26.87|
| Report |206.3|186.8|5.792|26.87|

Equal-weight passage change for Cue was −117.1 cents with a paired
95% bootstrap interval of −218.8 to −22.2. The five “she” group
switches improved from 434.6 to 129.9 cents MAE. The six “he” group
switches worsened from 263.1 to 272.7. The small sample and earlier
mixed evidence across books limit this result.

I listened to level-matched originals and syntheses near the strongest
gains and failures. In 823-020 Cue approaches the lively delivery before
“she said”. The pitch drop is 625 cents versus 660 recorded and 169
for Parent. The synthesis still breathes audibly at a short break.
In 825-004 Cori holds back before “he agreed” and the synthesis moves
through too quickly. In 823-053 “Do you” loses its upward urgency.
Cue goes up 66 cents into “he hesitated a moment” while Cori goes down
756. The long synthetic silence feels disconnected. No clicks or
accidental loops stood out. The neutral timbre is familiar but the
characters remain less distinct. Keep the current default.

## Reproduction

Use the local alignment and GPU environment from the
[Seacole preparation](neural-seacole-inventory.md). After prepare_willows,
run its dictionary extension, MFA, control_data and control_clause steps
with the inventory path below. The dialogue sidecar uses only clips and
locator timestamps and can be made before forced alignment.

~~~bash
set -eu
. local/env.sh
s="$PWD/local/cori-speech/catalog-92/sources"
b="$s/moving-pictures"
i="$b/inventory"
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
r=local/picture-dialogue
mkdir -p "$r"
python -m training.corpus.fetch_catalogue_book moving-pictures "$b"
PYTHONPATH="$asr/deps" python -m training.corpus.prepare_willows "$b" "$i" \
  local/cori-speech/vosk-model-small-en-us-0.15 --edition moving-pictures --whisper-model "$asr/small-en"
for book in secret-agent-v2 seacole moving-pictures; do
  python -m training.corpus.catalogue_dialogue "$s/$book" "$s/$book/inventory" --edition "${book%-v2}"
done
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
fit=local/turn-attribution/fit
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" --edition moving-pictures \
  --model parent "$p" --model role "$fit/role.pt" --model cue "$fit/cue.pt" --model report "$fit/report.pt"
python -m training.corpus.fetch_catalogue_book moving-pictures "$b" --development 21 22 23 24 25
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/frozen" "$r/scored" \
  --edition moving-pictures --harmonics --whisper-model "$asr/small-en"
python -m experiments.evaluation.turn_register "$r/frozen" "$r/scored"
python -m experiments.evaluation.turn_attribution "$r/frozen" "$r/scored"
~~~
