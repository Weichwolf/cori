# Word pitch labels from stable vowel frames

Retain the ordinary-label correction as a listening candidate. Both
corrections reduce the mean pitch error across fresh passages, and
the checked targets give no consistent gain over ordinary measurements
in decoded audio.

Compare two sets of word pitch targets for the same bounded correction
to the selected neural reader. The correction observes the contextual
text features and the reader's predicted pitch and timing. It can move
each word up or down in pitch within its clause and leaves the original
phone durations in place.

## Data and targets

Use the exact retained clause transcripts from the four earlier books
and from Secret Agent sections 1–10. Take one of every three sorted
clips from the earlier fitting tracks and all clips from the added
inventory. Keep the established validation tracks 5, 110, 211 and 326
separate. Recover quotes from the clip text and preserve punctuation.
Join aligned adjacent clauses up to the end of a sentence or the end
of the usable clip. Retain groups of 4–60 words. Freeze text-only
word features and base predictions before reading the training labels.

The ordinary target is the mean log-F0 across the voiced speech frames
of the word. The checked target uses vowel frames at least one frame
away from an aligned phone boundary. It retains original pitch
measurements where Praat cross-correlation is also voiced and within
70 cents. Give both fits the exact same eligible words with at least
two checked frames, so differences reflect the target values rather
than coverage. Short vowels, weak voicing and some words receive no
checked target. Agreement of two pitch methods is a proxy for reliable
measurement. The checked target also changes which part of the word is
supervised.

The one-block, 64-wide attention head learns a bounded scalar shift per
word, centred among predicted voiced words in its clause. Use the same
loss for both fits. Train on a smooth L1 error in pitch and a log loss
on the direction of word-to-word pitch changes at least 100 cents
apart, over up to four words within a clause. Use seeds 601 and 602 for
400 steps and average their corrections.

## Evaluation

The 6,220 fitting groups contain 91,029 words. Ordinary labels cover
89,878 words and checked labels cover 46,718. Among the comparable
labels the median difference is 39.7 cents and the 90th percentile is
170.1 cents. There are 10,143 changes greater than 100 cents.
Validation has 290 groups with 5,066 ordinary and 2,650 checked labels.
Each GPU fit took 2.12–2.39 seconds on the RTX 3060 and peaked at
1,285 MiB allocated, excluding text feature and target preparation.

| Reader | Ordinary target MAE, common words | Checked target MAE, common words | Ordinary direction agreement | Checked direction agreement |
|---|---:|---:|---:|---:|
| Parent | 146.48 cents | 175.74 cents | 84.84% | 78.33% |
| Ordinary labels | 143.88 cents | 173.79 cents | 85.98% | 79.68% |
| Checked labels | 145.06 cents | 171.31 cents | 85.49% | 81.18% |

These scores use the predicted control clock. Each fit agrees best
with its own target definition.

Freeze Vocos readings on [15 declared passages](../protocols/secret-agent-word-label-development.json)
from Secret Agent chapters XI and XII, part 2, before fetching either
reserved audio section. Verify the edition and retain only paragraphs
whose original audio can be located and lexically aligned. Compute
pitch, duration and level-normalized log-mel distances on the shared
word spans. Also measure direction agreement for changes of at least
100 cents within clauses. The [modern text prompts](../protocols/modern-word-labels.json)
provide a separate playback comparison.

Fourteen paragraphs aligned, with 685 words and 4,160 shared voiced
measurements. Paragraph 512-121 did not meet the text anchor threshold.
On the four-book panel, 64 reused passages contain 1,869 words.

| Reader | Secret Agent median F0 error | Secret Agent direction agreement | Secret Agent median mel error | Four-book median F0 error |
|---|---:|---:|---:|---:|
| Parent | 96.47 cents | 87.16% | 5.441 dB | 111.73 cents |
| Ordinary labels | 94.11 cents | 88.33% | 5.428 dB | 112.95 cents |
| Checked labels | 94.89 cents | 87.35% | 5.441 dB | 114.19 cents |

The two corrections reduce mean F0 error on 11 of the 14 fresh
passages each. For the ordinary labels, the change in equal-weighted
passage means is −5.67 cents, with a descriptive 95% bootstrap
interval of [−8.21, −3.03]. For the checked labels the change is
−5.22 cents [−8.54, −1.88]. On the four earlier books this measure
changes by −2.36 [−4.36, −0.50] and −1.18 [−3.47, +1.07] cents
while median error increases. These intervals resample passages
and do not account for dependence between passages in one recording.

On the reserved sections, the median passage pitch span is 516
cents in the recordings, 562 from the parent and 524 and 508 for
ordinary and checked labels. Direction agreement uses 1,028 eligible
word pairs. Both fits preserve all text-only clocks on the 64
earlier passages and four modern prompts. Level-matched playback
files were prepared. Direct auditory evaluation was unavailable in
this session, so the results reflect waveform measurements.

## Reproduction

```sh
. local/env.sh
base="$PWD/local/cori-speech/catalog-92/sources/secret-agent-v2"
run="$base/word-labels"
mkdir -p "$run"
python -m experiments.neural.word_label_trials freeze "$base/inventory" "$run/controls.pt"
python -m experiments.neural.word_label_trials labels "$run/controls.pt" "$run/labels.pt"
python -m experiments.neural.word_label_trials fit "$run/labels.pt" "$run/models"

panel="$PWD/experiments/protocols/secret-agent-word-label-development.json"
python -m experiments.evaluation.willows_panel "$base/book.txt" "$run/frozen" \
  --edition secret-agent --protocol "$panel" \
  --model parent local/cori-speech/neural/neural.pt \
  --model ordinary "$run/models/ordinary.pt" --model checked "$run/models/checked.pt"
python -m training.corpus.fetch_catalogue_book secret-agent "$base" --development 12 14

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$base" "$run/frozen" \
  "$run/scored" --edition secret-agent --protocol "$panel" --accents \
  --whisper-model "$asr/small-en"
```
