# Timing short phrases between commas

Keep Inverted. In “It was, in fact, a sledge”, Cori reads straight through
both commas. The alignment has two zero gaps. The current reader takes
448 ms too long across “was, in fact, a”. Both new contenders leave that
error unchanged. More training increases validation error.

## Experimental design

Use the [comma study](neural-joins.md) inventory and chapter split.
Select one to four words between consecutive commas, including lists and
dialogue tags. This rule makes no claim about syntax. Of 2,307 windows,
995 share at least one word or pause with another window. Split by track
into 1,448 for fitting, 382 for selection and 477 for diagnostics. Only
the timing heads hold out the latter chapters. The parent has seen those
inventory chapters. Development tracks and locked excerpts stay out of fitting.

Project both full-sentence boundary contexts with a shared 48-unit layer
and 25% dropout. A second 48-unit layer also sees the parent clock and
phone counts. Predict log-duration changes bounded by ±0.35 for the
neighbouring words and up to four inside words. Predict additive changes
bounded by ±150 ms for each gap. Enforce two frames per speech phone and
nonnegative gaps. Average shared budgets before rounding to the 256-sample
hop at 22,050 Hz. Pass gradients through rounding. Ignore padding.

Parts uses mean smooth L1 word error plus half the gap error. Whole adds
0.4 times inside speech error, 0.25 times inside speech plus both gaps
error and 0.25 times total error including neighbours. Speech holds the
gaps fixed under the Whole objective. All errors use 100 ms units and a
0.35 transition. Run full-batch AdamW at 0.0015 with gradient norm capped
at one. Across 24 RTX 3060 fits with seeds 701–704 and 705–708, each took
1.27–7.69 s including periods of concurrent rendering. Peak PyTorch
allocation in the trainer reached 106 MiB.

Select the trained checkpoint with lowest mean of the five validation
MAEs relative to step zero, averaged across four seeds. All six groups
selected step 10. Total validation MAE in ms for the first seeds follows.

| Steps | 0 | 5 | 10 | 20 | 40 | 80 | 160 | 320 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole |151.22|153.85|149.11|150.42|161.37|181.98|190.98|194.70|
| Speech |151.22|151.11|149.19|148.13|153.44|160.27|165.91|168.32|
| Parts |151.22|150.98|148.21|149.75|157.12|168.72|179.98|181.57|

On the 477 reserved windows the parent total MAE is 184.38 ms. The pairs
below give the first and second seed groups. Averaging logits barely changes
the result. Many windows retain every original frame count after rounding.

| Model | Mean single MAE | Ensemble MAE | Unchanged windows |
|---|---:|---:|---:|
| Whole |182.43 / 182.36|182.34 / 182.17|160 / 159|
| Speech |182.90 / 183.00|183.34 / 183.00|109 / 106|
| Parts |182.52 / 182.46|182.56 / 182.19|193 / 176|

## Text-only playback

Freeze controls and PCM from text before scoring against the recordings.
The first 64 passages yield 32 windows in 19 passages. A further 109 yield
45 in 34. Use the second seed group for the latter. Joint and Separate
predict one comma at a time. All entries give mean absolute errors in ms.

| Measure | Inverted | Joint | Separate | Whole | Speech | Parts |
|---|---:|---:|---:|---:|---:|---:|
| First total |165.48|173.00|170.06|173.00|173.42|171.35|
| First streamed total |168.03|175.54|172.60|175.54|175.96|173.89|
| Further total |215.77|201.90|209.60|208.16|210.52|210.00|
| Further inside speech |73.26|68.78|69.04|72.05|72.31|70.93|
| Further gap |90.05|92.11|89.68|89.77|90.05|90.03|
| Further audible quiet |95.78|99.78|97.11|95.33|96.00|95.56|
| Further overlapping total (16) |246.58|211.03|231.99|220.58|224.09|226.26|
| Further total with a gap below 50 ms (18) |199.76|201.25|202.47|208.79|206.21|202.34|

For Whole minus Inverted the 95% passage bootstrap intervals are
[−4.21, 22.09] and [−22.10, 6.10] ms (10,000 draws, seed 463).
The two panels also change seeds. Neither establishes a reliable gain.
On the further 2,905 words Whole gives median mel, pitch and duration
errors of 5.426 dB, 119.44 cents and 22.54 ms. Inverted gives 5.428,
119.44 and 22.38. The pitch and spectral targets remain unmet.

## Listening

I compared active-level matched originals, Inverted and candidates.
Whole brings “after a painful parting” from 51 ms short to 4 ms short,
yet misses Cori's amused lift on “so much more artistic”. “And we beheld”
goes from 342 to 435 ms long. The conspicuous separation before “stretched”
breaks the flow. “Stood beside him” improves from 143 to 50 ms short but
the breath and emphasis around “despair” remain more regular than Cori's.
“To record” worsens from 352 to 410 ms long. Parts leaves “streamed up”
462 ms short and adds weight to “partly from curiosity”. The voice is
recognisable but softer and more uniform in its stresses than the originals.

I listened blind to 48 pairs on 24 new texts. Scores give candidate wins,
losses and ties against Inverted. Exact PCM matches count as ties.

| Mode | Parts | Identical | Whole | Identical |
|---|---:|---:|---:|---:|
| Full |2/2/8|6|2/2/8|7|
| Streamed |2/1/9|5|1/1/10|7|

I initially preferred one side in seven identical pairs. Small preferences
here are unreliable. “The train was” isolates “was”, “no, no, no” has
little variation and “she whispered” has a prominent breath. The streaming
list of blankets and pillows sounded evenly spaced. I heard no clear clicks
or unintended loops. Both CPU WAV tests below were intelligible, with a
longer sentence break in streaming. No sound device was needed.

## Reproduction

Start with the rhythm shards and the comma study outputs under local/joins.

```bash
. local/env.sh
p=local/asides-replay
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.aside_data local/rhythm local/joins/data.pt "$p/data.pt"
python -m experiments.neural.aside_trials "$p/data.pt" "$p/fit"
python -m experiments.neural.aside_trials "$p/data.pt" "$p/repeat" --seeds 705 706 707 708
python -m experiments.neural.aside_audit "$p/data.pt" "$p/fit" "$p/repeat"
for i in full stream confirm; do
  opts=()
  split=()
  d=fit
  if test "$i" = stream; then opts=(--stream); fi
  if test "$i" = confirm; then split=(--remainder); d=repeat; fi
  models=("$w/inverted" "local/joins/$d"/{joint,separate} "$p/$d"/{whole,speech,parts})
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "${opts[@]}" "${split[@]}"
  python -m experiments.neural.aside_score "$p/$i" "${models[@]##*/}" "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" "${models[@]##*/}" "${split[@]}"
done
for i in fresh live; do
  opts=()
  prompt=modern-asides
  d=fit
  if test "$i" = live; then opts=(--stream); prompt+=-repeat; d=repeat; fi
  for m in "$w/inverted" "$p/$d"/{parts,whole}; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh parts 7309924177449460372
fresh whole 1511994801918335466
live parts 3983911910571732580
live whole 1624426172874540222
PAIRS
t='It was, in fact, the wrong address. We walked back.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/parts" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/parts" -o "$p/cpu-stream.wav"
```
