# Clause register and pitch motion

Keep Inverted. Integrated slopes reduced movement error on the streamed
panel. The difference was small and uncertain on the remaining passages.
Neither pitch peaks nor blind listening justified promotion. A timing
audit suggests a more useful experiment on spoken joins across commas.

## Training and playback

Use the [checked inventory cache](neural-history.md) with clip IDs.
Keep groups of complete punctuation units together through sentence
endings. Verify passage order, word order, inventory membership and
chapter assignments. Exclude tracks 5, 110, 211 and 326 from fitting and
selection. There are 6,292 fit and 1,427 selection sequences with up to
66 words. Leave the third inventory partition unused.

Replace the prominence head on Inverted. Use two width-128 Transformer
layers with lexical, frozen contextual, predicted duration and predicted
pitch and voicing inputs. Average a register logit over each clause in
sentence context and bound it by tanh. Subtract the mean of the movement
prediction on supported halves per clause. Add register and movement,
then scale the entire clause down if necessary to bound corrections by
173 cents. Keep the existing phone clock, cadence and decoder.

| Variant | Movement within each punctuation unit |
| --- | --- |
| Register | Zero |
| Level | Direct predicted correction per word half |
| Slope | Cumulative sum of half-word increments starting at clause onset |
| Code | Probability-weighted mean of 32 centred contours |
| Top | Most likely contour from the Code checkpoint per seed |

For Code, remove the mean pitch residual on shared voiced halves and
clip to ±173 cents. Use linear interpolation onto eight knots indexed by
relative word position, keeping early and late halves separate. Cluster
these 16-value vectors on fit chapters using 30 masked Lloyd iterations
with support weights capped at one. Initialize from clauses with support
mass at least six. Ignore labels with fewer than two supported halves.
The separate selection labels never update the dictionary. One-word
clauses use knot zero. Reader checkpoints contain only the learned
dictionary and text network.

Use the existing smooth L1 pitch and sentence spread loss at weight 1.6.
Add absolute errors for clause register, centred pitch and adjacent
half-word differences at weights 0.3, 0.4 and 0.25 respectively. Require
at least two voiced frames in each half on both clocks. Differences
never cross clause boundaries. Add 0.15 times code cross entropy at
clause onsets for Code. Train with fused AdamW at 0.0008, gradient norm
limit one and batches of 128. Choose the trained step minimizing the
mean of the five errors relative to step zero averaged over four seeds.
Average predictions across the chosen checkpoints.

The RTX 3060 completed 16 fits with seeds 681–684 in 6.62–23.12 s
each and eight longer fits with 685–688 in 12.97–46.66 s each. These
times include variable overlap with rendering, excluding cache and
dictionary preparation. Peak allocated memory was 1,298 MiB per fit.

| Head | Inner pitch MAE in cents at 25 / 50 / 100 / 200 / 400 / optional 800 | Selected | Selected movement MAE |
| --- | --- | ---: | ---: |
| Slope | 157.03 / 157.18 / 155.00 / 155.79 / 154.97 | 400 | 118.62 |
| Code | 154.02 / 153.59 / 152.82 / 152.40 / 153.60 | 400 | 119.15 |
| Level | 154.22 / 155.39 / 153.51 / 153.82 / 153.96 | 200 | 118.12 |
| Register | 156.84 / 157.09 / 157.13 / 156.10 / 158.22 | 200 | 120.37 |
| Slope repeat | 155.91 / 155.57 / 156.81 / 154.45 / 153.31 / 156.33 | 200 | 119.66 |
| Code repeat | 153.83 / 153.33 / 153.54 / 152.38 / 153.82 / 156.82 | 200 | 119.35 |

## Audio evaluation

Freeze controls, gains and waveforms for every reader from text before
scoring each panel. Check identical phone and word clocks frame by frame.
Measure voiced halves at an 85 Hz pitch floor on common support. Report
pitch MAE and pitch standard deviation averaged over passages. Register
and movement MAE average clauses. Movement is the signed pitch change
between consecutive supported halves without bridging missing points.
Rise and fall measure direction agreement for recorded changes of at
least 100 cents, averaged within each eligible clause first. Peak is the
fraction matching the highest mean-pitch word, requiring three supported
words and a 50-cent lead in the recording. This is only a proxy for
emphasis. Intensity, timing and voice quality also matter.

| Panel and reader | Pitch MAE | Spread | Register MAE | Movement MAE | Rise % | Fall % | Peak % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full 64 Inverted | 161.90 | 215.67 | 123.73 | 149.99 | 76.4 | 89.5 | 59.7 |
| Slope | 161.74 | 211.45 | 120.35 | 147.59 | 73.7 | 90.2 | 57.0 |
| Top | 163.38 | 212.40 | 120.96 | 148.17 | 73.4 | 90.4 | 58.4 |
| Code | 162.81 | 209.26 | 120.64 | 148.41 | 72.7 | 89.4 | 57.7 |
| Level | 162.07 | 210.65 | 123.03 | 147.25 | 73.1 | 90.3 | 62.4 |
| Register | 162.82 | 220.44 | 119.46 | 150.41 | 73.2 | 89.2 | 56.4 |
| Stream 64 Inverted | 163.57 | 233.12 | 124.09 | 150.68 | 73.2 | 90.3 | 62.7 |
| Slope | 163.05 | 222.97 | 122.00 | 147.07 | 72.9 | 91.2 | 62.0 |
| Top | 164.11 | 224.00 | 121.26 | 146.55 | 71.4 | 91.7 | 62.0 |
| Remaining 109 Inverted | 166.82 | 221.32 | 116.57 | 155.13 | 75.6 | 90.4 | 58.8 |
| Slope repeat | 171.45 | 216.15 | 122.61 | 154.42 | 74.7 | 90.9 | 60.1 |
| Top repeat | 169.75 | 215.72 | 117.67 | 153.29 | 74.6 | 91.1 | 55.1 |
| Code repeat | 168.73 | 211.75 | 118.50 | 153.28 | 74.8 | 90.5 | 58.4 |
| Register | 169.57 | 224.95 | 117.94 | 154.74 | 74.6 | 90.7 | 58.8 |

There were 259 / 259 / 410 clauses and 149 / 150 / 243 eligible peaks.
Recorded spread was 271.62 / 271.46 / 266.83 cents. Slope's paired 95%
movement interval against Inverted was −6.45 to −0.71 cents streamed
and −4.15 to +3.09 on the remaining passages, using 5,000 passage
resamples. On the latter its register error increased by 6.05 cents
(interval +1.05 to +11.48). These are exploratory comparisons.

On the remaining 2,905 words the median log-mel distances for Inverted,
Slope, Top, Code and Register were 5.428, 5.423, 5.417, 5.425 and
5.424 dB. Common voiced pitch medians were 118.08, 122.83, 122.83,
121.54 and 121.12 cents. Word duration median stayed at 22.38 ms
with p90 at 79.41 ms. No clear improvement survives across measures.

## Personal listening and timing

I compared anonymous active-level matched pairs against Inverted on
two new sets of twelve prompts checked against the inventory. The second
set changes text, streaming mode and initialization together. A single
listener and small panels limit confidence.

| Reader | Wins | Losses | Ties | Shuffle seed |
| --- | ---: | ---: | ---: | ---: |
| Full Slope | 4 | 5 | 3 | 8985647079002790614 |
| Full Top | 3 | 6 | 3 | 4352725991329678587 |
| Stream Slope repeat | 3 | 5 | 4 | 13552180936320693211 |
| Stream Top repeat | 4 | 4 | 4 | 10163097769063749781 |

The contrast between “green” and “red” is audible but restrained. “She
rang you?” lacks a convincing expression of surprise. Streamed replies
often have an audible breath and a uniform gap. I heard no clear clicks
or repeats. CPU-only Slope produced a 4.78 s WAV and 5.15 s streamed WAV.
The request to hurry sounded unusually calm.

I checked the largest full pitch improvements and regressions against
the level-matched recordings. “Huge black shapes” in 211-0006-6 sounds
more connected in Cori's voice. The readers preserve her light British
timbre but add space before “huge” and “grotesque”. In 326-0001-897 the
reader takes 5.11 s against 4.41 s and overarticulates the continuation.
In 05-0012-4 all readers take 8.48 s against 7.25 s. The separation in
“was, in fact,” initially sounded like extra pauses. The aligned gaps
add only 58 ms. Speech on “was”, “in” and “fact” adds 208, 61 and
101 ms respectively.

Across 361 internal commas the mean signed gap error was +13.7 ms and
MAE 93.5 ms. At the 53 with recorded gaps below 50 ms, the preceding
word adds 33.9 ms and the gap adds 104.6 ms on average. At 246 gaps of
at least 250 ms the gap bias is −26.9 ms. Conditioning on measured
duration introduces selection bias. These groups diagnose timing and
cannot be used for inference. Test whether text predicts the combined
duration of the two adjacent words and the gap.

## Reproduction

Use the [lab environment](../../docs/control-lab.md) and the rhythm inventory shards.

```bash
. local/env.sh
w=local/cori-speech
p=local/shape-replay
mkdir "$p"
python -m experiments.neural.history_data local/rhythm "$p/data.pt"
python -m experiments.neural.shape_trials "$p/data.pt" "$p/fit"
python -m experiments.neural.shape_trials "$p/data.pt" "$p/repeat" --seeds 685 686 687 688 --modes slope code --extend
for i in full stream confirm; do
  opts=()
  split=()
  models=("$w/inverted" "$p/fit"/{slope,top})
  if test "$i" = full; then models+=("$p/fit"/{code,level,register}); fi
  if test "$i" = stream; then opts=(--stream); fi
  if test "$i" = confirm; then
    split=(--remainder)
    models=("$w/inverted" "$p/repeat"/{slope,top,code} "$p/fit/register")
  fi
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "${opts[@]}" "${split[@]}"
  python -m experiments.neural.reliable_score "$p/$i" "${models[@]##*/}" --shape "${split[@]}"
  python -m experiments.neural.pace_score "$p/$i" "${models[@]##*/}" "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" "${models[@]##*/}" "${split[@]}"
done
python -m experiments.neural.shape_seams "$p"
for i in fresh live; do
  opts=()
  prompt=modern-shape
  d=fit
  if test "$i" = live; then opts=(--stream); prompt+=-repeat; d=repeat; fi
  for m in "$w/inverted" "$p/$d"/{slope,top}; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh slope 8985647079002790614
fresh top 4352725991329678587
live slope 13552180936320693211
live top 10163097769063749781
PAIRS
t='“Hurry up,” she called. We were already running as fast as we could.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/slope" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/slope" -o "$p/cpu-stream.wav"
```
