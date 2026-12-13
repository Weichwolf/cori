# Predicting comma timing with the surrounding words

Keep Inverted. The clearest gain comes when a single word is surrounded
by commas. The joint objective improves timing on both development panels
there. The effect on longer asides remains unreliable. In particular,
the first two joins in “It was, in fact, a sledge” still take too long.

## Inventory and model

Reuse the [rhythm inventory](neural-rhythm.md) speech clocks before
prominence and cadence. Match every clip and punctuation unit to the
reconstructed passages, and check every track before fitting. Recompute
the parent sentence punctuation median from the same full-sentence
features, rounded to the 256-sample hop at 22,050 Hz. For each internal
comma take the preceding word's speech duration, intervening silence
and following word's speech duration. The alignment gap includes any
breath in that region. The existing reader already knows these inventory
chapters. Exclude development tracks 5, 110, 211 and 326 throughout.

Split 10,401 commas by [inventory chapter](neural-history.md) into
6,665 training examples, 1,697 for selection and 2,039 for checking
the selected ensembles. There are 598 words shared between commas.
All examples use complete available sentence context, including
punctuation-bounded units at passage edges. The frozen text encoder
supplies the comma and both neighbouring tokens. Combine these vectors
with the parent lexical features for a 2,452-dimensional input.

Project to 64 SiLU units with dropout 0.25. Concatenate the three
predicted durations divided by 200 ms and the two phone counts divided
by four. Predict log word adjustments bounded by ±0.32 and an additive
gap adjustment bounded by ±180 ms. Keep at least two frames per speech
phone and allow gaps down to zero. Average competing estimates for
shared words before rounding. Use straight-through rounding in training,
including neighbouring predictions when sampling a comma. At playback
average four sets of logits before adjusting the clock and allocate
each word's frames across its original phones. Keep unrelated gaps fixed.

| Mode | Objective and prediction |
| --- | --- |
| Gap | Adjust only the gap |
| Separate | Predict all three durations with mean smooth L1 error in 100 ms units, beta 0.3 |
| Joint | Add half the smooth L1 error on total duration, beta 0.5 |
| Flow | Add 0.25 times cross entropy for a recorded gap below 50 ms and mix the adjusted gap toward 20 ms by that probability |
| Gate | Fit word errors and binary cross entropy. Shorten the parent gap toward 20 ms when predicted probability exceeds 0.25, with full strength at 0.75 |

Use fused AdamW at 0.0015, gradient norm limit one, batches of 256
commas and 800 updates. Fit seeds 691–694 first, then 695–698 with
Gate replacing Gap. Each of the 32 RTX 3060 fits took 2.07–3.27 s
excluding preparation and peaked at 153 MiB of allocated GPU memory.
Minimize the mean of left, gap, right and total MAE divided by their
parent values across seeds, choosing among trained checkpoints.

| Mode | Inner total MAE in ms at 25 / 50 / 100 / 200 / 400 / 800 | Selected step |
| --- | --- | ---: |
| Joint | 100.61 / 100.71 / 102.60 / 106.06 / 110.95 / 116.07 | 50 |
| Flow | 104.17 / 101.96 / 101.20 / 103.76 / 108.35 / 115.21 | 100 |
| Gap | 100.73 / 101.65 / 103.05 / 104.93 / 108.03 / 112.02 | 25 |
| Separate | 100.13 / 100.62 / 102.04 / 104.78 / 109.02 / 113.81 | 50 |
| Gate | 100.15 / 99.37 / 99.97 / 101.12 / 103.86 / 106.77 | 50 |
| Separate repeat | 100.06 / 100.12 / 101.89 / 105.56 / 109.01 / 114.67 | 50 |
| Joint repeat | 101.34 / 100.48 / 102.51 / 106.25 / 111.21 / 116.43 | 50 |
| Flow repeat | 104.63 / 101.76 / 101.28 / 104.36 / 108.57 / 114.92 | 100 |

The parent inner total MAE is 100.68 ms. The 2,039 reserved inventory
predictions have 104.53 ms parent MAE, 102.03 / 101.72 for Joint and
102.06 / 101.85 for Separate in the two runs. On the 217 boundaries
around shared words, Joint yields 111.40 / 111.10 against 121.57.
These are clock estimates. Actual playback follows below.

## Independent chapters

Freeze all controls, gains and WAVs from text before opening the
corresponding references. Verify common speech phone identities and
unchanged internal non-comma gaps. Measure quiet as the longest run of
20 ms windows 30 dB below peak window power within 450 ms of the gap.
Total means the absolute error of the sum of the two words and gap.
This allows errors of opposite sign to cancel. All entries are MAE in ms.

| Panel and reader | Left | Gap | Right | Total | Quiet | Total for gaps below 50 ms | Total for gaps ≥250 ms | Total around shared words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full 64 Inverted | 41.23 | 92.46 | 27.64 | 105.96 | 91.21 | 151.65 | 94.64 | 95.72 |
| Joint | 40.00 | 93.57 | 26.57 | 104.97 | 91.49 | 149.21 | 92.95 | 84.11 |
| Flow | 40.21 | 93.92 | 27.03 | 104.66 | 92.06 | 155.55 | 91.24 | 83.59 |
| Gap | 41.23 | 92.71 | 27.64 | 105.75 | 90.64 | 151.65 | 94.09 | 97.37 |
| Separate | 39.75 | 92.95 | 27.04 | 104.47 | 92.48 | 145.87 | 93.44 | 82.89 |
| Stream 64 Inverted | 41.06 | 92.70 | 27.72 | 106.56 | 89.65 | 157.15 | 95.26 | 95.72 |
| Joint | 39.78 | 93.98 | 26.65 | 106.13 | 93.62 | 156.77 | 93.46 | 85.25 |
| Flow | 40.05 | 94.33 | 27.20 | 106.02 | 92.48 | 161.66 | 91.96 | 86.08 |
| Remaining 109 Inverted | 54.25 | 94.22 | 35.16 | 119.75 | 95.18 | 151.34 | 109.05 | 194.62 |
| Separate | 51.68 | 93.60 | 34.28 | 116.60 | 96.18 | 141.38 | 105.83 | 171.63 |
| Gate | 52.30 | 93.68 | 34.89 | 119.77 | 93.64 | 139.62 | 109.69 | 188.82 |
| Joint | 51.33 | 95.26 | 34.28 | 116.37 | 97.64 | 145.67 | 103.37 | 164.63 |
| Flow | 51.80 | 94.32 | 34.88 | 118.12 | 95.09 | 148.15 | 105.76 | 177.86 |

The first 64 passages cover 141 commas in 59 passages, with 19 short,
96 long and 14 around shared words. The remaining 109 use the second
seed group and cover 220 commas in 99 passages with 34 short, 150 long
and 25 around shared words. The duration subsets use recorded lengths
only for diagnostics and cannot determine inference choices.

On the second panel, the paired 95% interval for Joint's total error
difference is −8.18 to +1.12 ms across 10,000 passage resamples.
Around shared words the interval is −44.47 to −15.09 ms, with nine of
eleven passages improved. On the first panel it is −18.24 to −4.98 ms
over just seven passages. These are small, exploratory subsets.
Separate reduces short-gap total error by 9.96 ms on the second panel,
but the remaining signed bias is still +124.71 ms. The streamed quiet
error for Joint increases by 3.97 ms. On the second panel of 2,905
words, median mel distances span 5.425–5.428 dB, pitch error is 119.44
cents on common voiced points and word duration changes from 22.38 to
22.29 ms at the median.

## Personal listening

I judged randomized, active-level matched pairs against Inverted on
24 new texts checked for inventory overlap. Multiple models share
prompts. These are one listener's observations. Identical pairs count
as ties. Streaming also changes the texts and seeds.

| Reader | Wins | Losses | Ties | Identical | Shuffle seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate | 6 | 1 | 5 | 1 | 17659275256698382465 |
| Joint | 3 | 3 | 6 | 1 | 13552489542488024794 |
| Flow | 4 | 3 | 5 | 0 | 6231421324017559423 |
| Separate streamed | 3 | 5 | 4 | 0 | 13882492857716767334 |
| Gate streamed | 3 | 4 | 5 | 3 | 6201739470295644500 |

Some asides, including “of course”, sound slightly easier in Separate.
The timing difference is often hard to hear. In the streamed lists the
pauses remain regular. “Raise your hand” sounded close to “race” on both
sides despite the dictionary's final voiced consonant. I heard no clear
click, repetition or abruptly cut breath. Separate rendered on CPU in
full and streamed mode, producing 4.13 and 4.60 seconds of audio.

I listened to matched excerpts including the strongest Joint improvement
and loss. In 211-0032-11 the extra time before “simply wiped us out”
helps, but Cori gives the repetition more force. In 211-0041-7 “I lay
still” already has a conspicuous breath before the reporting phrase and
Joint stretches the transition. In 05-0012-4 the total around “was”
is 280 ms too long in Inverted and 315 ms too long in Joint. The
synthetic voice is recognizable but lacks Cori's continuous articulation.
Gate speeds up “we were, as we believed” in 05-0007-11 and rushes “yet”
in 05-0063-5. Separate leaves too much space after “record” in 05-0075-8.
A useful next test is to model both boundaries of an aside together,
including the reduction of unstressed words and breaths inside it.

## Reproduction

Use the [lab environment](../../docs/control-lab.md) with both rhythm passage shards.

```bash
. local/env.sh
p=local/joins-replay
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.join_data local/rhythm "$p/data.pt"
python -m experiments.neural.join_trials "$p/data.pt" "$p/fit"
python -m experiments.neural.join_trials "$p/data.pt" "$p/repeat" --seeds 695 696 697 698 --modes gate separate joint flow
python -m experiments.neural.join_audit "$p/data.pt" "$p/fit"/{gap,separate,joint,flow} "$p/repeat"/{separate,joint,flow,gate}
for i in full stream confirm; do
  opts=()
  split=()
  models=("$w/inverted" "$p/fit"/{joint,flow})
  if test "$i" = full; then models+=("$p/fit"/{gap,separate}); fi
  if test "$i" = stream; then opts=(--stream); fi
  if test "$i" = confirm; then
    split=(--remainder)
    models=("$w/inverted" "$p/repeat"/{separate,gate,joint,flow})
  fi
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "${opts[@]}" "${split[@]}"
  python -m experiments.neural.join_score "$p/$i" "${models[@]##*/}" "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" "${models[@]##*/}" "${split[@]}"
done
for i in fresh live; do
  opts=()
  prompt=modern-joins
  models=("$w/inverted" "$p/fit"/{joint,separate,flow})
  if test "$i" = live; then
    opts=(--stream)
    prompt+=-repeat
    models=("$w/inverted" "$p/repeat"/{separate,gate})
  fi
  for m in "${models[@]}"; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh separate 17659275256698382465
fresh joint 13552489542488024794
fresh flow 6231421324017559423
live separate 13882492857716767334
live gate 6201739470295644500
PAIRS
t='It was, in fact, the wrong address. We walked back.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/separate" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/separate" -o "$p/cpu-stream.wav"
```
