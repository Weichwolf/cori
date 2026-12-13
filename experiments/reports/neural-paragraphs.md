# Timing at paragraph breaks

The selected neural model reads an explicit blank line after a period,
question mark or exclamation mark as a paragraph boundary. The CLI keeps
single newlines available for wrapping or line-oriented streaming. When
streaming, the previous sentence can already have played by the time the
blank line arrives. Extend the next leading silence by the remaining duration,
retaining at least the usual six frames. The stream cannot retract a long
pause already emitted. Very long streamed sentences use the available chunk.

## Evidence and training

A search for “whisper”, “low voice” and “under his/her/my breath” in
786 mixed quotation training passages found just two explicit cases
(28-0021 and 345-0017). A dedicated whisper predictor would have little
direct supervision. The lost paragraph before “They raised him up” in
326-0005 suggested checking the original layout. In the corrected training
inventory, require exact aligned word agreement, adjacent complete clauses
and gaps from 0 to 3.5 seconds. Count words after the CLI's normalization.

| Ending | Within paragraph | Median ms | Across paragraphs | Median ms |
|---|---:|---:|---:|---:|
| Period | 1,624 | 1,010 | 596 | 1,455 |
| Question | 183 | 510 | 60 | 1,390 |
| Exclamation | 360 | 380 | 34 | 1,550 |

Fit on all 2,857 training boundaries. Reserve clips with first SHA256
byte of the clip ID below 51 for inner evaluation, then refit on all
training clips. A SiLU MLP uses ten cues covering layout, punctuation,
clause lengths and the first word of the next clause. Use full-batch AdamW
at .02 and smooth L1 with beta .15 seconds. Clamp output to .7–2 seconds
and average four networks. Inference averages first and then clamps.
Only explicit paragraphs receive these predictions.

Absolute error in milliseconds on 139 inner paragraph boundaries. A single
training median scored 311.4 ms, separate medians by punctuation 311.9 ms.

| Width | Seeds | 25 epochs | 50 | 100 | 200 | GPU seconds for eight fits |
|---|---|---:|---:|---:|---:|---:|
| 4 | 475–478 | 414 | 324 | 313 | 306 | 2.45 |
| 32 | 475–478 | 323 | 305 | 291 | 276 | 1.71 |
| 4 | 479–482 | 424 | 314 | 303 | 284 | 2.40 |
| 32 | 479–482 | 323 | 303 | 289 | 277 | 1.66 |

32 fits in total on the RTX 3060. Peak allocated tensors under 19 MiB for
this step. Select width 32, 385 parameters per model, seeds 475–478 at 200
epochs. Keep the existing acoustic, pitch, intensity and breath models.

## Validation and listening

Restore blank lines and quotes in the validation transcripts. Freeze all
27 text-only passages, controls and WAVs for each arm before scoring the
33 paragraph transitions. Only two follow exclamations, none follow questions.
Compare predicted silence to aligned gaps. Also measure the longest quiet
run of 20 ms windows within the gap plus 450 ms on each side, relative to
the peak window power in the corresponding recording. This diagnostic can
miss breathy intervals or a boundary outside the search window.

| Model | Mean absolute gap error ms | Median | P90 | Quiet error at −25 / −30 / −35 dB |
|---|---:|---:|---:|---:|
| Previous | 682 | 595 | 1,252 | 661 / 659 / 666 |
| Fixed 1,450 ms | 348 | 241 | 699 | 355 / 352 / 346 |
| Selected | 264 | 171 | 545 | 268 / 269 / 262 |
| Repeat | 267 | 194 | 554 | 273 / 273 / 266 |

Selected improved 23 of 27 passages. The paired 95% interval for mean
change was −569 to −273 ms on controls and −562 to −213 ms at −30 dB
(10,000 whole-passage draws, seed 463). These are exploratory validation
results on reused chapters.

I compared level-matched readings directly to Cori. Before “They raised
him up” the model now waits 1,405 ms against 1,520 ms recorded and 662 ms
previously. The extra beat fits the scene, though the voice still sounds
too forceful. The largest apparent regression was after “God knows” in
211-0028. I heard a gap despite zero aligned silence. The local −30 dB
search found only 160 ms. Neither measure captures the whispered delivery
reliably. In two anonymous new-text panels I preferred the selected reading
7/12 and 9/12 times. Pauses helped suspense in “The line went dead” and
“I never saw him again” but could drag in quick exchanges about the coat
and key. The changed timing also affects synthesized breaths. One listener
and obvious timing differences limit the blind comparison.

CPU playback of “The house was dark” and the opening streamed paragraphs
were clear without obvious clicks or loops. Streaming produced 50.03 s of
audio in 9.28 s including startup, first bytes at 4.31 s before EOF. Across
24 sentences warm median first block latency was 92 ms, warm real-time
factor .091 and peak block discrepancy 2.09 PCM counts.

## Paragraph breaks in dialogue

In 211-0028-5 the Gutenberg text has a blank line and two separate
quotations around “God knows.” and “Are you trying to hide?” The earlier
fixture reconstructed only the quoted state of each word. This merged
consecutive quotations. Keep explicit close and reopen events wherever
the aligned word clock permits. Restore closing question and exclamation
punctuation before streaming. The source layout and the supplied word
sequence are preserved.

Train a small correction to the existing paragraph duration predictor.
Use the original ten inputs and five more indicating which sides are
quoted, whether a quote closes and reopens, and whether either side has
at most three words. There are 438 paragraph seams with some quoted speech
on the fitting inventory. The median observed gap is 1,230 ms when
entering a quote (141 seams), 1,570 ms when leaving one (114), 1,320 ms
between separate quotes (123), and 1,405 ms within a quote (60).
Only three gaps are under 500 ms.

Screen one SiLU hidden layer of width 4, 16 or 48 with three seeds
(791–793). Compare absolute duration with a residual added to the parent
prediction. Use smooth L1 in seconds (beta .12), AdamW at .012 and full
batches of 348 seams. Hold out 90 seams by clip (first SHA256 byte below
51). Select the step by ensemble MAE. On the RTX 3060, the three seeds
took 1.09–1.86 s per setting and produced these errors in ms.

| Prediction | Width | MAE at 25 / 50 / 100 / 200 / 400 steps |
|---|---:|---:|
| Parent | | 261.05 |
| Absolute | 4 | 334.86 / 297.99 / 279.80 / 277.94 / 278.44 |
| Absolute | 16 | 315.00 / 284.29 / 277.18 / 287.93 / 299.82 |
| Absolute | 48 | 281.41 / 277.43 / 284.21 / 297.51 / 331.47 |
| Residual | 4 | 276.52 / 278.26 / 292.94 / 306.75 / 308.80 |
| Residual | 16 | 276.58 / 288.10 / 305.34 / 323.53 / 335.53 |
| Residual | 48 | 281.53 / 296.07 / 312.30 / 325.12 / 331.36 |

Refit width 4 at step 25 to test transfer of the residual, even though
the inner test favours the parent. Freeze both readers from text on the
same 27 development passages before opening their recordings. Only
seams selected by the new inputs can change. Streaming credits the tail
already emitted. That tail still sets a lower bound on the gap.

| Streamed paragraph seams | Count | Aligned MAE, parent / residual | Quiet MAE at 30 dB, parent / residual |
|---|---:|---:|---:|
| All | 33 | 264 / 240 ms | 265 / 246 ms |
| At least one side quoted | 17 | 306 / 258 ms | 315 / 278 ms |
| Across consecutive quotes | 4 | 379 / 331 ms | 345 / 310 ms |

For all seams the paired passage bootstrap 95% intervals are
[−46, −1] ms for aligned gaps and [−42, 4] ms for audible quiet.
These are exploratory measurements on a reused development panel.
The gap after “God knows” remains long at 1,103 ms, compared with
1,138 ms from the parent and 160 ms of quiet in the original. The
gap before that line improves by 209 ms. In 05-0015-10 the residual
overextends the break after “the open sea” by another 128 ms.

On eight fresh texts the candidate changes five total durations, all
between −35 and −93 ms. A prose control, a reporting-clause control
and a dialogue with no blank line have identical PCM. Both full and
streamed CPU playback produced nonempty WAV files. Direct audio
inspection was unavailable in this run. The residual stays experimental.

```sh
. local/env.sh
p=local/quote-paragraph-replay
w=local/cori-speech
python -m experiments.neural.quote_paragraph_trials "$p"
for m in inverted quoted; do
  python -m experiments.evaluation.modern_readings "$p/new/$m" attention --stream \
    --models "$p/models/$m" --prompts experiments/protocols/modern-quote-paragraphs.json \
    --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/new/inverted/attention" "$p/new/quoted/attention" \
  "$p/blind" --seed 3347096753
```

## Reproduction

Follow the [lab setup](../../docs/control-lab.md) through the selected model. Use fresh
local output directories.

```bash
w=local/cori-speech
python -m training.fit.paragraph_trials "$w/paragraphB" --first-seed 479
python -m experiments.neural.paragraph_playback local/para-eval "$w"/{relative/selected,paragraph/pooled,paragraph/32}
python -m experiments.neural.paragraph_playback local/para-repeat "$w"/{relative/selected,paragraphB/32}
for suffix in '' -extra; do
  for model in relative/selected paragraph/32; do
    python -m experiments.evaluation.modern_readings "local/para-panel$suffix/${model##*/}" attention --models "$w/$model" --prompts "experiments/protocols/modern-paragraphs$suffix.json" --corpus "$w/dash-joins/four-books/clips.json"
  done
done
python -m experiments.evaluation.listening_pairs local/para-panel/{selected,32}/attention local/para-blind --seed 3019512148008635867
python -m experiments.evaluation.listening_pairs local/para-panel-extra/{selected,32}/attention local/para-second --seed 2108356199268106483
python -m experiments.evaluation.stream_trials local/para-stream --prompts experiments/protocols/modern-paragraphs.json
CUDA_VISIBLE_DEVICES='' ./cori.py neural $'The house was dark.\n\nThen a light came on.' -o local/para-cpu.wav
```
