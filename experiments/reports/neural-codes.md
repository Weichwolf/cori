# Discrete contours for neural Cori

Keep Inverted. A code chosen from recorded pitch and timing can recover
substantial movement. With text alone the posterior mean is cautious,
while picking its peak sometimes gives a lively but misplaced accent.
The strong first listening result for peak selection warrants keeping
the checkpoints. The validation errors and audible misses rule out a
long training run on the current objective.

## What the codes capture

Use the [passage history split](neural-history.md) and its pre-cadence,
pre-prominence frame clock. Recheck clip IDs against inventory and
development exclusions. Use 13,923 complete punctuation units for fitting
and 3,411 for inner selection. The separate head-test partition stays
unused. The base reader has seen inventory chapters. All chapter-level
audio evaluation below uses the separate development tracks.

Encode each clause's residuals in units of 0.2 log duration and 173 cents
per voiced word half. Require two frames per half on both clocks. Clip
residuals to ±2. Project word centres onto eight equally spaced knots
and encode the three weighted averages and three support values per
knot using a 128-unit SiLU layer. Select one learned template with a
hard maximum and straight-through softmax gradients. Each template has
eight bounded three-value knots. Interpolate back to words. Minimize
masked smooth L1 with beta 0.5 and subtract 0.03 times entropy of average
assignment probabilities. Use AdamW at 0.005, batch 512 and 1,500 updates.

All codes were used on the inner split. Mean individual teacher pitch
MAE in cents is shown below. The uncorrected prediction has 157.21 cents
MAE. Step zero uses a random template.

| Codes | Step 100 | Step 500 | Step 1500 | Largest final code share across seeds |
| --- | ---: | ---: | ---: | ---: |
| 8 | 131.10 | 123.28 | 123.94 | 21.7% |
| 32 | 126.74 | 115.29 | 115.64 | 8.2% |
| 128 | 126.35 | 112.32 | 111.18 | 2.5% |

## Text prediction

A two-layer width-128 Transformer sees lexical and punctuation features,
frozen contextual vectors, predicted duration, pitch and voicing support.
Pool logits over all words in a clause. Train Small, Medium and Large
with cross entropy for 8, 32 and 128 codes. Hybrid adds learned word
residuals to the 32-code mean before tanh. Direct uses only the word
head with a zero template. Both minimize the previous pitch loss with
spread weight 1.6 plus half the rhythm timing loss. Hybrid adds 0.25
times cross entropy. No teacher or recorded code enters the reader.

Use AdamW at 0.0008, gradient norm limit one, batches of 192 and seeds
671–674. Repeat Medium and Hybrid with 675–678, including new teachers.
The RTX 3060 completed 16 teacher fits in 2.87–3.72 s each and 28 text
fits in 4.36–14.87 s each with up to 1,478 MiB allocated per text fit.
Times exclude preparation and overlap some rendering.

Choose the trained step with lowest mean inner cross entropy for pure
code prediction. For residual heads minimize mean relative pitch, spread
and duration errors against step zero. Average four head predictions at
playback. Top takes the most likely code separately in each head before
averaging. Code indices have no shared meaning across seeds.

| Text head | Inner cross entropy at 25 / 50 / 100 / 200 / 400 | Selected step | Accuracy | Majority |
| --- | --- | ---: | ---: | ---: |
| Small | 2.013 / 2.003 / 1.985 / 1.960 / 1.976 | 200 | 24.72% | 20.68% |
| Medium | 3.352 / 3.319 / 3.260 / 3.219 / 3.223 | 200 | 9.56% | 7.56% |
| Large | 4.693 / 4.634 / 4.549 / 4.467 / 4.454 | 400 | 4.24% | 1.80% |
| Hybrid | 3.353 / 3.322 / 3.263 / 3.205 / 3.208 | 200 | 10.11% | 7.56% |
| Medium repeat | 3.355 / 3.314 / 3.259 / 3.224 / 3.213 | 400 | 9.98% | 6.50% |
| Hybrid repeat | 3.356 / 3.321 / 3.261 / 3.206 / 3.194 | 400 | 10.94% | 6.50% |

Direct selected step 200 with inner pitch MAE 151.42 cents. The
following inner diagnostics use ensemble pitch MAE in cents before
waveform synthesis. Frequency uses the training distribution for every
clause. Rotated uses the preceding row's posterior. Teacher alone uses
recorded inner features for offline reconstruction.

| Codes | Frequency | Rotated | Text mean | Text top | Teacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 153.00 | 153.42 | 150.74 | 160.19 | 116.58 |
| 32 | 153.16 | 153.18 | 151.86 | 166.29 | 107.71 |
| 128 | 153.30 | 153.47 | 151.30 | 160.36 | 103.13 |

For 128 codes the RMS pitch correction reaches 103 cents with teacher
selection, 82 with Top and 37 with the text mean. Larger inventories
improve reconstruction far more than text prediction.

## Frozen audio

Freeze each panel's controls, gain and audio before reading references.
Check phone identity and fixed pauses. Pitch MAE and spread use shared
voiced word halves at an 85 Hz floor with equal passage weight. Mel and
pitch medians use the word-aligned book analysis. Compare within rows
of the same panel because voiced support changes.

| Panel and model | Pitch MAE cents | Pitch spread cents | Word MAE ms | Median mel dB | Median pitch cents |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full 64 Inverted | 161.76 | 215.37 | 30.43 | 5.427 | 111.73 |
| Small | 163.52 | 199.96 | 30.43 | 5.429 | 112.95 |
| Medium | 164.83 | 199.02 | 30.42 | 5.432 | 112.95 |
| Large | 163.54 | 198.64 | 30.40 | 5.433 | 111.73 |
| Medium Top | 170.90 | 211.39 | 30.47 | 5.463 | 126.73 |
| Hybrid | 160.96 | 199.30 | 30.42 | 5.438 | 109.96 |
| Direct | 159.35 | 200.50 | 30.49 | 5.421 | 108.24 |
| Stream 64 Inverted | 163.91 | 233.80 | 30.46 | 5.437 | 113.56 |
| Medium Top | 169.08 | 229.17 | 30.60 | 5.458 | 122.83 |
| Hybrid | 162.34 | 212.58 | 30.46 | 5.435 | 109.96 |
| Remaining 109 Inverted | 166.89 | 222.05 | 33.87 | 5.428 | 119.44 |
| Medium Top repeat | 173.27 | 206.06 | 34.13 | 5.441 | 129.90 |
| Hybrid repeat | 164.40 | 207.59 | 34.37 | 5.421 | 117.82 |
| Direct | 165.95 | 205.34 | 34.20 | 5.425 | 119.44 |

The first 64 passages have 1,869 words and the remaining 109 have
2,905. Recorded pitch spread is 272.01, 271.46 and 267.13 cents across
the three panels. On the final panel, paired 95% intervals for mean
pitch error differences against Inverted are +1.67 to +11.16 cents
for Top, −5.37 to +0.36 for Hybrid and −3.67 to +1.80 for Direct.
All three increase spread error by at least nine cents on average.
Hybrid's median word error is 22.54 ms with a 90th percentile of
80.84 ms. Pitch p90 remains 345 cents.

## Personal listening

I compared each candidate with Inverted in random order at matched
active level. The repeat set uses new prompts, streaming and new seeds,
so changes between sets cannot be attributed to one factor. The results
are subjective judgments by one listener. Each prompt was checked for
full-text overlap with the inventory.

| Panel | Candidate | Wins | Losses | Ties | Shuffle seed |
| --- | --- | ---: | ---: | ---: | ---: |
| Full | Medium Top | 7 | 2 | 3 | 3826464029682583534 |
| Full | Hybrid | 6 | 3 | 3 | 1351244958648065912 |
| Stream | Medium Top repeat | 6 | 4 | 2 | 14827793299052921915 |
| Stream | Hybrid repeat | 2 | 6 | 4 | 1660975188300512811 |
| Full | Direct | 5 | 4 | 2 | 17298639428750375124 |

Exclude Direct pair k because only one side used the repaired pronunciation.
In the first two pairs for k both sides pronounced the imperative “just
read” as past tense. The context rule now looks through “just” for an
auxiliary or a polite request interrupted by a dialogue tag. I verified
the long vowel in a fresh neural CLI render. Rebuilding now corrects
both sides. The original comparisons predate this fix.

Top sometimes gives a more definite stress on “the whole train” and
“three long years”. The delivery van warning still lacks urgency.
Breath noise at stream boundaries and equal spacing of lists stand out.
I heard no clear click or loop. CPU-only Top played to WAV in full and
streaming modes at 4.77 and 5.15 s of audio. “Hurry up” still sounds calm.

I also listened to the largest full pitch gains and losses alongside
the level-matched recordings. Top follows the turn in “Nor did I know”
better in 211-0019-10, but cuts the lead-in short. In 05-0008-10 it
overemphasizes separate chunks of “shut in, however, by ice”. Hybrid
and Direct leave too little space after “What hasn't?” in 211-0031-8.
Hybrid stretches the sledge description in 05-0012-4 and Direct sounds
overly careful in 326-0001-897. The light British voice is recognizable.
Cori's changes of pace and softer connected vowels remain distinct.

## Reproduction

Use the [lab environment](../../docs/control-lab.md) and regenerate the history
cache with clip IDs from the three rhythm shards.

```bash
. local/env.sh
p=local/codes-replay
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.history_data local/rhythm "$p/data.pt"
python -m experiments.neural.code_teacher "$p/data.pt" "$p/teachers"
python -m experiments.neural.code_prior "$p/data.pt" "$p/teachers" "$p/fit"
python -m experiments.neural.code_audit "$p/data.pt" "$p/teachers" "$p/fit"/{small,medium,large}
python -m experiments.neural.code_teacher "$p/data.pt" "$p/repeat-teachers" --sizes 32 --seeds 675 676 677 678
python -m experiments.neural.code_prior "$p/data.pt" "$p/repeat-teachers" "$p/repeat" --modes medium hybrid --seeds 675 676 677 678
for i in full stream confirm; do
  opts=()
  split=()
  models=("$w/inverted" "$p/fit"/{medium-top,hybrid})
  if test "$i" = full; then models+=("$p/fit"/{small,medium,large,direct}); fi
  if test "$i" = stream; then opts=(--stream); fi
  if test "$i" = confirm; then
    models=("$w/inverted" "$p/repeat"/{medium-top,hybrid} "$p/fit/direct")
    split=(--remainder)
  fi
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "${opts[@]}" "${split[@]}"
  python -m experiments.neural.reliable_score "$p/$i" "${models[@]##*/}" --retimed "${split[@]}"
  python -m experiments.neural.pace_score "$p/$i" "${models[@]##*/}" "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" "${models[@]##*/}" "${split[@]}"
done
for i in fresh live; do
  opts=()
  prompt=modern-codes
  models=("$w/inverted" "$p/fit"/{medium-top,hybrid,direct})
  if test "$i" = live; then
    opts=(--stream)
    prompt+=-repeat
    models=("$w/inverted" "$p/repeat"/{medium-top,hybrid})
  fi
  for m in "${models[@]}"; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh medium-top 3826464029682583534
fresh hybrid 1351244958648065912
live medium-top 14827793299052921915
live hybrid 1660975188300512811
fresh direct 17298639428750375124
PAIRS
t='“Hurry up,” she called. We were already running as fast as we could.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/medium-top" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/medium-top" -o "$p/cpu-stream.wav"
```
