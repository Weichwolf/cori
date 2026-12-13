# Does passage history change the reading of the same words?

Keep Inverted. With the most promising head, swapping the preceding clauses
changes predicted pitch by a median 14 cents in one run and 6 in the repeat.
The recordings vary much more than any of the readers. That larger variation
includes position within a clause, local syntax and performance choices.
Only the swap isolates the history state.

## Training

Start with [the three rhythm inventory shards](neural-rhythm.md). Keep
development tracks 5, 110, 211 and 326 out. Split the 103 remaining chapters
by track number modulo five. Remainder 3 selects checkpoints, remainder 2
tests the new heads and the rest trains them. The parent already knows
these inventory chapters. Only the separate development panel measures
performance on chapters unseen by the parent.

| Partition | Complete passages | Matched triples |
| --- | ---: | ---: |
| Fit | 4,360 | 4,754 |
| Selection | 1,048 | 278 |
| Head test | 1,361 | 348 |

Match three consecutive words within a punctuation unit, ignoring the
final mark. Take the first two distinct source clips per triple. Exclude
even single occurrences in earlier partitions from later pair selection.
Use all 149,787 words in 21,545 clauses to prepare inputs, zeroing test
targets before caching. Only the first partition contributes gradients.

Replace the prominence head. Project the mean of each clause's lexical,
duration and frozen contextual features into a width-128 GRU. Add its
output to projected word features including the base reader's early and
late pitch and voicing support. Predict log duration and both pitch
adjustments. Each head has 316,291 parameters. Local resets the GRU every
clause. It retains the previous punctuation and base reader context.
Past carries state, including between streaming chunks within one request.
The new recurrence sees no later clauses. Offline upstream features may
depend on the rest of the passage.

Use the rhythm pitch loss with spread weight 1.6 and half the timing
loss. Paired and Strong add 0.5 and 2 times the smooth L1 error on signed
changes between occurrences, in units of 0.2 log duration and 173 cents.
Require two voiced frames per half on both clocks in both occurrences
for pitch. Train on 32 pairs plus 64 random passages per update. Use
fused AdamW at 0.0015, gradient norm limit one and seeds 661–664. Repeat
the three strongest configurations with 665–668. The 28 RTX 3060 fits
used up to 1,334 MiB allocated per fit. Each initial 800-step fit took
5.89–6.76 s excluding preparation. Repeats took 6.35–28.1 s while
sharing the GPU with rendering.

Select by mean of five inner errors relative to step zero, averaged
over four seeds. These cover word timing, pitch, spread and paired
changes of log duration and pitch. Average selected head outputs before
rounding. These are prediction losses. Evaluate decoded audio separately.

| Head | 25 | 50 | 100 | 200 | 400 | 800 | Selected step | Repeat step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | .9930 | .9902 | .9910 | .9945 | 1.0060 | 1.0216 | 50 | 50 |
| Past | .9912 | .9867 | .9863 | .9914 | 1.0021 | 1.0234 | 100 | 50 |
| Paired | .9922 | .9933 | .9928 | .9934 | 1.0051 | 1.0193 | 25 | 100 |
| Strong | 1.0010 | 1.0014 | 1.0049 | 1.0073 | 1.0099 | 1.0266 | 25 | — |

Strong's best trained checkpoint already loses to zero. For a direct
check, hold each current clause fixed and rotate the previous state among
passages reaching the same clause index. Measure before rounding on
19,032 noninitial words and 36,622 supported halves using no targets.
Past changes by 1.78 ms and 13.99 cents at the median, then 1.08 ms and
5.67 cents on repeat. Paired changes by 0.08 ms and 2.53 cents, then
1.15 ms and 15.52 cents. Local has zero change throughout. The selected
steps differ, so the effect of seed alone is unknown.

## Rendered changes

Take the first 96 held triples by SHA-256 of space-joined words. Verify
the 168 passages against the training cache. Freeze text-only controls,
gain and audio for the full comparison before extracting references.
Score the change from first to second occurrence on the same 1,623
voiced points and 288 words across all readers. Count correct direction
on 1,023 changes of at least 100 cents and 127 changes of at least 30 ms,
giving half credit for no change.

| Reader | Median absolute pitch change, cents | Change MAE, cents | Direction | Median absolute duration change, ms | Change MAE, ms | Direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recording | 146.98 | 0 | — | 20.00 | 0 | — |
| Constant | 0 | 193.78 | 50% | 0 | 34.51 | 50% |
| Inverted | 82.46 | 190.93 | 62.5% | 11.61 | 27.97 | 69.7% |
| Local | 80.54 | 191.22 | 63.7% | 11.61 | 28.26 | 69.7% |
| Past | 76.96 | 194.93 | 62.3% | 11.61 | 28.50 | 69.7% |
| Paired | 74.74 | 187.14 | 63.0% | 11.61 | 28.29 | 69.7% |

Paired reduces pitch error while further compressing movement. The
95% bootstrap interval for the difference from Inverted spans −10.16
to +2.18 cents over 5,000 draws of triples. Shared passages make this
descriptive. Relative level also moves too little, 0.71–0.77 dB against
1.41 dB recorded. Among triples with at least twelve common pitch points,
I heard the largest relative gain on “you won't forget” and loss on
“why should I” in both settings, RMS matched against the recordings.
The synthetic second question lacks the marked change in attack and
pitch. These very short cuts are sensitive to alignment.

## Independent development chapters

Freeze each full and streamed panel from text before scoring. Check the
phone sequence and pause lengths. Each row covers 64 passages with
1,869 words. Give full / stream pairs. The mean pitch metric uses shared
voiced word halves with an 85 Hz floor and equal passage weight. Medians
use the book analysis on known clocks, with 11,827 / 11,857 common voiced
points. A win on one pitch statistic can reverse on the other.

| Reader | Mean word error, ms | Mean pitch error, cents | Median mel, dB | Median pitch, cents | Median word error, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inverted | 30.43 / 30.46 | 161.52 / 163.94 | 5.427 / 5.437 | 112.95 / 113.56 | 20.68 / 20.68 |
| Local | 30.56 / 30.61 | 162.62 / 163.78 | 5.441 / 5.431 | 113.19 / 113.56 | 20.77 / 20.93 |
| Past | 30.58 / 30.60 | 162.50 / 163.95 | 5.421 / 5.412 | 110.31 / 113.19 | 20.93 / 20.93 |
| Paired | 30.76 / 30.73 | 164.37 / 164.84 | 5.440 / 5.427 | 113.19 / 113.56 | 20.93 / 21.18 |
| Strong | 30.88 / 30.79 | 166.14 / 164.60 | 5.442 / 5.431 | 113.19 / 113.56 | 20.93 / 20.93 |

Past's full pitch difference from Inverted has a paired 95% interval
of −2.18 to +4.15 cents. Its word pitch p90 still reaches 345 cents.
I heard the largest full passage pitch gain and loss at matched active
levels. In 211-0031-8 the synthetic “What hasn't?” moves on too soon.
Cori leaves space and shifts into softer narration. In 326-0001-897 the
synthetic “in that direction” sounds deliberate and the following
clause drags. Both versions retain a recognisable light British voice
with a smoother, slightly buzzy vowel texture and conspicuous breath
gaps. Neither conveys the original's continuous phrasing.

## Blind listening

Check twelve new two-sentence prompts against the inventory. Reuse
six responses after contrasting events. I judged the 72 active-level
matched pairs before decoding each randomized order. Entries are wins,
losses and ties for the first named reader. Repeated prompts and one
listener limit interpretation.

| Comparison | Full | Stream |
| --- | ---: | ---: |
| Past against Inverted | 3 / 5 / 4 | 4 / 2 / 6 |
| Past against Local | 2 / 2 / 8 | 3 / 1 / 8 |
| Paired against Inverted | 3 / 4 / 5 | 4 / 2 / 6 |

“I can't believe it” sounds similarly restrained after winning a holiday
and losing photos. “Are you sure?” keeps much the same rise for pizza
and a kidney donation. Streaming adds audible air around otherwise
clear replies. I heard no obvious loop or click. CPU-only Past rendered
4.79 s full and 5.15 s streamed. “Hurry up” sounded calm, with an
excessive wait before the next sentence. No long run is justified.

## Reproduction

Use the [lab environment](../../docs/control-lab.md) and rhythm shards. Start with
a new output directory.

```bash
. local/env.sh
p=local/history-replay
w=local/cori-speech
mkdir -p "$p/matched"
python -m experiments.neural.history_data local/rhythm "$p/data.pt"
python -m experiments.neural.history_trials "$p/data.pt" "$p/fit"
python -m experiments.neural.history_trials "$p/data.pt" "$p/repeat" --modes local past paired --seeds 665 666 667 668
python -m experiments.neural.history_effect "$p/data.pt" "$p"/{fit,repeat}/{local,past,paired}
models=("$w/inverted" "$p/fit"/{local,past,paired})
python -m experiments.neural.history_panel "$p/matched" "${models[@]}" --freeze
python -m experiments.neural.history_panel "$p/matched" "${models[@]}"
for i in full stream; do
  opts=()
  j=fresh
  if test "$i" = stream; then opts=(--stream); j=live; fi
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "$p/fit/strong" "${opts[@]}"
  python -m experiments.neural.reliable_score "$p/$i" "${models[@]##*/}" strong --retimed
  python -m experiments.neural.pace_score "$p/$i" "${models[@]##*/}" strong
  python -m experiments.evaluation.rhythm_metrics "$p/$i" "${models[@]##*/}" strong
  for m in "${models[@]}"; do
    python -m experiments.evaluation.modern_readings "$p/$j/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-history.json --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r j a b seed; do
  python -m experiments.evaluation.listening_pairs "$p/$j/$a/attention" "$p/$j/$b/attention" "$p/ab-$j-$a-$b" --seed "$seed"
done <<'PAIRS'
fresh inverted past 11228252708238170377
live inverted past 1995018540677023479
fresh local past 15083197339878576966
live local past 14313146264159481903
fresh inverted paired 14979195793936812059
live inverted paired 15208699804343083155
PAIRS
t='“Hurry up,” she called. We were already running as fast as we could.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/past" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/past" -o "$p/cpu-stream.wav"
```
