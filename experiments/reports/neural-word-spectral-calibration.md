# Word-level spectral calibration through Vocos

[Frequency-weighted acoustic targets](neural-spectral-targets.md) improved
spectral distance by about a tenth of a decibel. The later
[frame-conditioned projection fits](neural-vocos-band-anchor.md) traded
harmonicity against spectral error. This experiment tests whether a
smooth output correction can learn a spectral bias from averages over
matched words. Training uses the predicted text clock.

## Training

Start from the anchor .35 seed 853 Vocos reader. Reuse the hash-bound
[text-clock cache](neural-mel-scales-waveform.md). It contains only
inventory passages and uses a separate chapter-based selection split.
Check its passage keys and fold assignments against the inventory
plan. Retain complete matching pronunciations with at least three
predicted frames and exclude words that touch the first or last four
frames of a passage. The resulting sets contain 2,804 words in 191
fitting passages and 809 words in 52 internal passages. Recompute the
parent Mel features and the frozen Vocos backbone on the saved
text controls before fitting.

Place 16 triangular frequency basis functions between 0 and 8 kHz,
spaced in Mel frequency, with a taper from 8 to 10 kHz. Each correction
adds the resulting log-amplitude curve at the Vocos output projection.
The global arm learns 16 shared coefficients. The adaptive arms learn
16 offsets and a linear projection from the frozen 512-dimensional
Vocos state. Fold the correction into the existing magnitude rows when
saving each checkpoint. Phase rows, the acoustic model, and the
inference clock remain byte-identical. The fold adds no inference
parameters or context.

Compare a word-averaged objective with a frame-matched objective on the
same predicted speech and with the same recorded targets. Calculate
Smooth L1 error on level-centred native Mel amplitude after waveform
synthesis. Both objectives add .15 times the other spectral objective,
.32 times harmonic-balance drift from the parent on voiced frames,
.22 times absolute log-level drift and .15 times mean squared log gain.
Use AdamW with learning rates .015 for offsets and .00018 for weights,
and four sampled passages per update. Use 400 updates with seeds 911
and 912. Select updates 50, 175 or 400 for all arms with the word objective
on the 52 internal passages. Keep the parent as a separate comparator.

| Arm | Trainable values | Selected updates 911 / 912 | Word spectral loss | Frame spectral loss | Harmonic drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | — | 0 | .22621 | .48353 | .00000 |
| Word, global | 16 | 175 / 400 | .22540 / .22541 | .48295 / .48304 | .00223 / .00170 |
| Frame, adaptive | 8,208 | 50 / 50 | .22452 / .22496 | .48085 / .48128 | .00353 / .00346 |
| Word, adaptive | 8,208 | 50 / 175 | .22474 / .22471 | .48233 / .48218 | .00336 / .00327 |

These are averages of the passage losses in natural-log amplitude.
Preparation takes 8.1 s, each fit 6.1–8.3 s, and peak allocated memory
is 1,134 MiB on an RTX 3060. The internal word and frame shifts are
small even when allowing the correction to depend on the Vocos state.

## Reserved readings

Predeclare 12 [Secret Agent paragraphs](../protocols/secret-agent-word-spectral-calibration.json)
across sections 12, 14 and 15. Exclude previously selected paragraphs
and take four of 55–170 words per section in SHA-256 order under
`word-spectral-calibration-v1:{section}:{index}`. Repeat on the existing
[Seacole panel](../protocols/seacole-inverted-mel.json). Freeze every
reader from text before scoring either recording. In addition to
standard word Mel distance, split its squared error into the squared
time-average spectral error and the variance around it on the
normalized word timeline.

All 22 paragraphs align, giving 1,047 Secret Agent words and 1,356
Seacole words. The initial locator found six Secret Agent paragraphs
in the nominal tracks. The remaining six belong to the earlier audio
tracks of the same printed chapters. Keep the text IDs and frozen
syntheses fixed, then locate each reference within both verified
reserved tracks for the printed chapter. The locator records the
source track and keeps the nominal one when both match. All control
and gain files match across readers, and no frozen render clips PCM.

| Panel and pooled median | Parent | Word, global 911 / 912 | Frame, adaptive 911 / 912 | Word, adaptive 911 / 912 |
| --- | ---: | ---: | ---: | ---: |
| Secret Agent Mel error, dB | 5.558 | 5.591 / 5.579 | 5.537 / 5.541 | 5.568 / 5.564 |
| Secret Agent word-average shape error, dB | 2.690 | 2.773 / 2.734 | 2.733 / 2.750 | 2.747 / 2.751 |
| Secret Agent within-word variation error, dB | 4.675 | 4.672 / 4.675 | 4.620 / 4.619 | 4.645 / 4.647 |
| Secret Agent strong voiced HNR error, dB | 3.641 | 3.630 / 3.638 | 3.630 / 3.614 | 3.637 / 3.611 |
| Seacole Mel error, dB | 5.337 | 5.370 / 5.358 | 5.311 / 5.318 | 5.354 / 5.332 |
| Seacole word-average shape error, dB | 2.504 | 2.562 / 2.540 | 2.547 / 2.534 | 2.560 / 2.533 |
| Seacole within-word variation error, dB | 4.584 | 4.583 / 4.584 | 4.542 / 4.536 | 4.562 / 4.564 |
| Seacole strong voiced HNR error, dB | 3.782 | 3.803 / 3.811 | 3.831 / 3.776 | 3.832 / 3.801 |

Median F0 error is 108.92 and 96.20 cents, and median duration error
is 23.31 and 20.84 ms for all arms, respectively. P90 Mel error is
7.343 / 7.285 dB for the parent and 7.327–7.334 / 7.216–7.222 dB for
the adaptive frame fit. For the adaptive frame arm, average the two
seeds per passage and give each passage equal weight. Mean Mel error
changes by −.010 dB [−.017, −.004] on Secret Agent and −.029 dB
[−.037, −.021] on Seacole with 10,000 paired draws and seed 911912.
The global and word-level adaptive fits have a higher passage-mean
Mel error on Secret Agent. The frame fit yields a small improvement
in spectral evolution with a small increase in average word-shape
error on both books.

## How much can a fixed equalizer address?

The time-varying component accounts for 73% of the parent's squared
Mel error on each panel. The squared global mean of the level-centred
band residual accounts for 6.8% on Secret Agent and 2.4% on Seacole.
These are decompositions of the measured error. A fixed band offset
can address the latter component in the metric, subject to the analysis
bands, normalization and floor. Even the fitted global curve increases
held error on both books.

Apply the same decomposition and active-level normalization to the
[repeated inventory clauses](neural-rhythm.md#repeated-inventory-speech).
Across 118 pairs and 397 words, the median between Cori's recordings
is 5.811 dB. Within-word variation accounts for 72% of the squared
distance. For the 29 same-chapter pairs and 102 words, the median is
5.827 dB and the share is 76%. A normalized word timeline still compares
different phone timings, strengths and inflections. Different delivery
and acoustic conditions contribute to these figures. They contextualize
the metric and leave the perceptual comparison to listening.

## Playback and listening

The seed 911 frame fit produces 6.235 s on CPU from a new prompt about
a damaged charging cable. The first PCM block arrives at 3.707 s
with stdin open. Fragmented input and a single write produce identical
PCM. The same-duration parent and frame audio differ by −31.0 dB in
active-level-matched RMS relative to the parent. This new-text pair
is in the blind listening queue.

Reference-first listening excerpts include the largest and smallest
frame-fit gains on each panel: `515-002` and `514-091`, and `717-003`
and `715-000`. The audio interface omitted the offered comparisons,
so the audible effect remains unverified. Keep these runs experimental.

## Reproduction

Rebuild the matching [text-clock cache](neural-mel-scales-waveform.md)
with the same reader or use the saved hash-bound cache.

```bash
. local/env.sh
r=local/word-spectral-calibration
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
mkdir -p "$r"
python -m experiments.neural.word_spectral_calibration \
    "$parent" local/mss-waveform/cache.pt "$r/fit"

models=(--model parent "$parent")
for arm in word-global frame-adaptive word-adaptive; do
    for seed in 911 912; do
        name=$arm-$seed
        models+=(--model "$name" "$r/fit/$name.pt")
    done
done
p=experiments/protocols/secret-agent-word-spectral-calibration.json
b="$s/secret-agent-v2"
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/secret-frozen" \
    --edition secret-agent --protocol "$p" "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/seacole/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol experiments/protocols/seacole-inverted-mel.json "${models[@]}"

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/secret-frozen" "$r/secret-scored" \
    --edition secret-agent --protocol "$p" --mel-breakdown --harmonics \
    --whisper-model "$asr/small-en"
python -m experiments.evaluation.willows_score "$s/seacole" "$r/seacole-frozen" "$r/seacole-scored" \
    --edition seacole --protocol experiments/protocols/seacole-inverted-mel.json \
    --mel-breakdown --harmonics --aligned-reference local/vocos-inverted-mel/seacole-scored
```

For natural variation, use `rhythm_variation.pairs` on
`local/cori-speech/dash-joins/clause-units.json`, extract matching
recorded clauses with `rhythm_variation.original` and scale active RMS
to .1 using the same 20 ms window and 30 dB gate as the held-panel
scorer. Use `rhythm_variation.measure` on each reading, then subtract
the two word-Mel timelines. The average along the time axis and the
residual after subtracting it provide the two components. Group by
identical track IDs for the within-chapter result.
