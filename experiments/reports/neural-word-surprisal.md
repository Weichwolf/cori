# Contextual word surprisal for audiobook prosody

This study tests whether the difficulty of predicting a word from its
sentence helps Cori predict word pitch or the distribution of speech time
within a clause. Each comparison holds the acoustic model, Vocos decoder,
fitting chapters, network size and training seeds fixed. Both arms already
use the same frozen contextual word embeddings. Both receive word frequency.
Only one receives the contextual surprisal columns.

## Design

Reuse the [six-book word contour inventory](neural-word-pitch-contours.md).
It supplies 6,696 fitting units and 1,194 separate checkpoint-selection
units. Count frequency on the fitting texts, which have 9,596 word types.
Estimate surprisal using all 12 layers and the original masked-token head
of the pinned BERT base checkpoint. Mask all WordPieces of each selected
word, average their negative log probabilities and add the raw and
sentence-centred scores. Mask every fifth word in one pass, with a maximum
of 190 content pieces per window. On 409 internal check words, grouped
masking differs from masking one word at a time by 0.335 nats of mean
absolute error with Pearson correlation 0.9805. It takes 18.9 seconds to
prepare the cached features on CUDA.

The pitch variants start from the two expanded contour heads with the
three new input weights initialized to zero. They retain the original
pitch, movement and nearby-word losses and add a squared deviation
penalty of .12 against the warm contour. Fit width 64 and one attention
block with AdamW at .00030. Select checkpoints by internal half-pitch
MAE plus .25 times within-word movement MAE.

The timing variants keep the expanded contour head frozen. Train a
separate width-64, one-block head to assign length factors to spoken
words within each clause. Normalize the observed word lengths to the
parent's clause speech budget and apply a smooth L1 loss to the log
ratio, with a squared log-change penalty of .12. Fit at .00045 and
select by internal word-duration MAE. At inference, allocate whole
frames while preserving each clause's total speech time and each pause
length. Retain each phone and keep at least two frames for phones that
already have two. Interpolate the pitch correction on the resized phones.

Both experiments draw 64 sentence groups per update with inverse
square-root book weighting. Train seeds 981 and 982 to 1,000 updates.
Compare checkpoints at 100, 400 and 1,000, then average the two selected
heads. Both pitch comparisons select updates 400 and 100. Each timing
fit selects the final update. Runs take 7.5–8.5 seconds per pitch fit
and 5.1–5.7 seconds per timing fit.

## Internal checks

| Pitch head | Half-word MAE (cents) | Within-word movement MAE (cents) | High-surprisal half MAE (cents) |
| --- | ---: | ---: | ---: |
| Expanded contour | 157.916 | 108.649 | 151.612 |
| Frequency | 157.764 | 108.490 | 151.358 |
| Frequency and surprisal | 157.770 | 108.489 | 151.363 |

| Timing head | Duration MAE (ms) | High-surprisal duration MAE (ms) |
| --- | ---: | ---: |
| Original clock | 29.776 | 41.067 |
| Frequency | 29.303 | 40.191 |
| Frequency and surprisal | 29.264 | 40.099 |

The high-surprisal subset uses a sentence-relative score above 2.5 nats
and includes 7,713 pitch halves and 3,877 timed words. Internal timing
errors are measured after normalizing each clause's speech budget.

## Held narration

Freeze all six text-only readers on both panels before opening the
references. The Scarlet Letter panel covers nine predeclared passages
from sections 11, 17 and 22 of the reserved edition. Six passages and
658 words pass reference alignment. Passage `611-012` lacks a verified
text endpoint. The reference word labels differ in `617-027` and `622-004`.
All ten Seacole passages and 1,356 words pass. The pitch variants preserve
the phone clock and gain arrays byte for byte. The timing variants retain
phone order, individual pause durations, clause speech budgets and final
PCM sample counts across all 19 frozen passages.

The error medians use the same words or voiced samples for all readers.
HNR uses shared samples with reference HNR of at least 10 dB. Movement is
the absolute error in the difference between the two voiced half-word
means. It is available on 335 Scarlet Letter and 713 Seacole words.

| Panel and variant | Log-Mel (dB) | F0 (cents) | Movement (cents) | Duration (ms) | HNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scarlet Letter, parent | 5.640 | 128.30 | 83.46 | 26.15 | 3.97 |
| Scarlet Letter, expanded contour | 5.670 | 122.83 | 62.93 | 26.15 | 3.98 |
| Scarlet Letter, pitch frequency | 5.661 | 121.11 | 66.05 | 26.15 | 3.85 |
| Scarlet Letter, pitch surprisal | 5.665 | 121.11 | 66.05 | 26.15 | 3.86 |
| Scarlet Letter, timing frequency | 5.652 | 119.44 | 65.03 | 26.10 | 3.95 |
| Scarlet Letter, timing surprisal | 5.623 | 119.44 | 61.97 | 26.10 | 3.94 |
| Seacole, parent | 5.337 | 96.20 | 70.43 | 20.84 | 3.77 |
| Seacole, expanded contour | 5.323 | 91.14 | 53.18 | 20.84 | 3.75 |
| Seacole, pitch frequency | 5.321 | 91.14 | 53.18 | 20.84 | 3.70 |
| Seacole, pitch surprisal | 5.318 | 91.14 | 53.13 | 20.84 | 3.69 |
| Seacole, timing frequency | 5.315 | 91.14 | 56.03 | 20.93 | 3.69 |
| Seacole, timing surprisal | 5.303 | 92.35 | 55.68 | 21.02 | 3.72 |

Use 10,000 paired passage bootstrap draws per book. Adding surprisal to
the pitch head changes Scarlet Letter mean movement error by −0.58 cents
(95% interval −0.96 to −0.24) and Seacole by +0.23 cents (−0.14 to +0.65).
The timing head's surprisal contribution to mean duration error is
−0.09 ms (−0.50 to +0.30) in Scarlet Letter and −0.03 ms (−0.23 to +0.18)
in Seacole. Timing surprisal reduces Scarlet Letter mean F0 error by
2.22 cents (0.21 to 4.30) against the expanded contour. Timing with
frequency alone recovers 1.69 cents of that difference. Both timing
comparisons have uncertain F0 effects in Seacole. The HNR direction for
adding surprisal to timing also varies by book.

## Playback and decision

Both timing variants play a new two-sentence dialogue about a projector
and adapter on CPU. Each produces 7.082 seconds of audio and starts
returning PCM with stdin still open. A cold spot check receives first
PCM 5.11 seconds after launch with frequency and 6.61 seconds with
surprisal. The streamed PCM matches the corresponding WAV byte for byte
in each case. Audio tool output was unavailable for direct listening.
Level-matched comparison files are retained locally, including the
largest timing improvement and regression in each book.

The measured effects are small and inconsistent across books. Keep the
expanded contour as the research reference for this comparison. The
default reader and deployment bundle retain their previous checkpoints.
The 365 unit tests and all 48 frozen corpus cut checks pass.

## Reproduce

Reuse the `controls.pt`, `labels.pt` and `fit/contour-expanded.pt` outputs
from the [word pitch contour study](neural-word-pitch-contours.md).

```sh
r=local/word-surprisal
w=local/word-pitch-contours
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
mkdir -p "$r"
python -m experiments.neural.word_surprisal_trials prepare \
    "$parent" "$w/controls.pt" "$w/labels.pt" "$r/features.pt"
python -m experiments.neural.word_surprisal_trials fit \
    "$parent" "$w/fit/contour-expanded.pt" "$w/labels.pt" "$r/features.pt" "$r/fit"
python -m experiments.neural.word_surprisal_timing \
    "$parent" "$w/fit/contour-expanded.pt" "$w/controls.pt" "$r/features.pt" "$r/timing"
```

Use `experiments.evaluation.willows_panel` with the two protocols below.
Pass `--model NAME PATH` for the original parent and expanded contour,
then for the `frequency.pt` and `surprisal.pt` variants from each fit.
Check the frozen manifest of each book before opening either reference.
Use `experiments.evaluation.willows_score --accents --movement --harmonics
--mel-breakdown`. Use the pinned local `small-en` checkpoint to locate
the Scarlet Letter references and the previous aligned reference for
Seacole. The exact texts and exclusions are fixed in the
[Scarlet Letter](../protocols/scarlet-letter-word-surprisal.json) and
[Seacole](../protocols/seacole-inverted-mel.json) protocols.
