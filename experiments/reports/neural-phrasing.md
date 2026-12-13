# Sentence phrasing and unpunctuated headings

Keep the existing neural breath predictor. Use the blank lines supplied by the
reader to separate a heading from its opening sentence. These changes affect
timing. The acoustic network and neural vocoder are unchanged.

## Sentence experiment

Across the four inventory books, 90,296 training and 3,176 validation positions
had at least two words on each side within a clause. Only 46 validation gaps
reached 120 ms. The new model takes frozen BERT first-piece features for
both adjacent words in whole sentence context with punctuation. The temporal
convolutions operate inside each clause. The baseline uses clause context.

The loss combines binary cross entropy at gap thresholds, adjacent voiced log
pitch error (weight 0.05), neighbouring break detection (0.25) and optionally
smooth L1 (beta 0.3) on both words' log durations and log RMS relative to the
clause median. Padding is masked. AdamW at 0.002 with gradient norm capped
at one ran eight epochs per seed. Each fit took 1.69–2.77 GPU seconds and
1,097–1,142 MiB peak allocated on RTX 3060, excluding feature extraction.

Epoch four, probability threshold 0.5, six-word spacing. Hits require 120 ms,
false insertions have at most 35 ms of reference gap. MAE includes zeros.

| Model | Width / layers | Auxiliary weight | Seeds | Average precision | Hits | False | Gap MAE (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Existing | | | | .5679 | 21 | 8 | 5.764 |
| Sentence | 96 / 2 | 0 | 492–494 | .4975 | 22 | 11 | 6.042 |
| Light | 96 / 2 | .025 | 492–494 | .5238 | 24 | 12 | 6.112 |
| Emphasis | 96 / 2 | .10 | 492–494 | .5070 | 24 | 14 | 6.190 |
| Wide | 192 / 3 | .10 | 492–494 | .5103 | 19 | 4 | 5.383 |
| Wide repeat | 192 / 3 | .10 | 495–498 | .5249 | 24 | 11 | 5.736 |
| Joint average | 192 / 3 | .10 | 492–498 | .5131 | 21 | 9 | 5.608 |
| Half joint, half existing | | | | .5471 | 21 | 8 | 5.625 |

Joint MAE at epochs 2, 4, 6 and 8 was 5.644, 5.608, 5.526 and 5.643 ms.
Epoch six caught only 19 gaps. The early reduction in false insertions
did not hold on repeat. No longer run is justified yet.

## Listening and timing

Freeze controls and WAVs from text for all three arms before opening the
validation recordings for playback comparison. The 23 passages each have
a clause of at least 18 words. These are reused development passages.
Across 468 ordinary positions joint reduced control gap MAE from 14.334 to
12.514 ms and found 11 of 23 pauses versus ten, with two false insertions
versus four. Nine passages improved. Timing measures the explicit control
gap, which may include breath sounds.

In level-matched playback joint gave the Martians passage room before
“under cover” and removed a distracting break after “dark”. Both voices
missed the pause after “series”. I still hear less pitch movement and
less distinct changes of emphasis than in the recordings. On 16 fresh
anonymous pairs three were identical. I liked joint on “driver” and
“night”, but it broke up the performance date in “tickets”. Many differences
were slight. This was one listener and provides limited evidence.

## Heading timing selected for neural

Training alignments contained 19 unpunctuated breaks with one blank line
and 39 with at least two. Their medians were 900 and 2,370 ms. Preserve
explicit breaks and suppress inferred breaths within two words of them.
Keep the existing paragraph model for punctuated sentences. Streamed input
counts newlines across chunks and subtracts the preceding tail.

One additional position in the 23 passages was a heading. After “How it ended”
the reference gap was 2,500 ms, the previous prediction 279 ms, joint 348 ms
and the selected model 2,368 ms. The entire MAE reduction from 19.040 to
14.584 ms over 469 positions came from this one heading. I heard clearer
separation and a remaining hesitation after “distance”. In twelve anonymous
new pairs I preferred the separated headings in all twelve. Both arms
broke “First things first” after “things”. The two-word suppression rule
was added after this listening pass. On replay the title stayed together.
No obvious clicks or loops in the excerpts heard.

CPU-only “The Green Door” and streamed samples sounded clean. Streaming
produced 61.44 seconds in 9.89 seconds, first PCM at 4.30 seconds cold,
median warm first block at 95 ms. Pipe and batch sample totals agreed and
peak block error was below one PCM16 unit. These short prompts contain
long pauses, so the speed ratio is specific to this panel.

## Reproduce

Use the [lab setup](../../docs/control-lab.md) through the paragraph model and fresh output paths.

```bash
w=local/cori-speech
python -m experiments.neural.phrasing_data local/phrasing.pt
python -m training.fit.phrasing_trials local/phrasing.pt "$w/sentence-breath"
python -m training.fit.phrasing_trials local/phrasing.pt "$w/sentence-breathB" --modes wide --seeds 495 496 497 498
python -m experiments.neural.phrasing_compare local/phrasing.pt "$w/phrasing-joint" "$w"/sentence-breath{,B}
python -m experiments.neural.unmarked_layout "$w/layout"
cp "$w/layout/attention.pt" "$w/neural/neural.pt"
python -m experiments.neural.phrasing_playback local/phrasing-final "$w"/{paragraph/32,phrasing-joint/joint,layout}
for panel in phrasing layout; do
  candidate=phrasing-joint/joint
  seed=16775355091122632842
  if [[ $panel == layout ]]; then candidate=layout; seed=8507742603335172513; fi
  for model in paragraph/32 "$candidate"; do
    python -m experiments.evaluation.modern_readings "local/$panel-panel/${model##*/}" attention --models "$w/$model" \
      --prompts "experiments/protocols/modern-$panel.json" --corpus "$w/dash-joins/four-books/clips.json"
  done
  python -m experiments.evaluation.listening_pairs "local/$panel-panel/32/attention" "local/$panel-panel/${candidate##*/}/attention" "local/$panel-blind" --seed "$seed"
done
CUDA_VISIBLE_DEVICES='' ./cori.py neural $'The Green Door\n\n\nThere was no number on the house.' -o local/layout-cpu.wav
python -m experiments.evaluation.stream_trials local/layout-stream --prompts experiments/protocols/modern-layout.json
```
