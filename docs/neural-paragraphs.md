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

## Reproduction

Follow the [lab setup](control-lab.md) through the selected model. Use fresh
local output directories.

```bash
w=local/cori-speech
python tools/paragraph_trials.py "$w/paragraphB" --first-seed 479
python tools/paragraph_playback.py local/para-eval "$w"/{relative/selected,paragraph/pooled,paragraph/32}
python tools/paragraph_playback.py local/para-repeat "$w"/{relative/selected,paragraphB/32}
for suffix in '' -extra; do
  for model in relative/selected paragraph/32; do
    python tools/modern_readings.py "local/para-panel$suffix/${model##*/}" attention --models "$w/$model" --prompts "protocol/modern-paragraphs$suffix.json" --corpus "$w/dash-joins/four-books/clips.json"
  done
done
python tools/listening_pairs.py local/para-panel/{selected,32}/attention local/para-blind --seed 3019512148008635867
python tools/listening_pairs.py local/para-panel-extra/{selected,32}/attention local/para-second --seed 2108356199268106483
python tools/stream_trials.py local/para-stream --prompts protocol/modern-paragraphs.json
CUDA_VISIBLE_DEVICES='' ./cori.py neural $'The house was dark.\n\nThen a light came on.' -o local/para-cpu.wav
```
