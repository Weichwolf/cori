# Connected speech across commas

Keep the Inverted clock. Repair one missing final /t/ separately in the
neural text front end. The timing comparison below predates that repair.

## Training

Start with the [comma inventory](neural-joins.md) and its track splits
(6,665 fit, 1,697 selection, 2,039 check). Of 10,401 aligned commas,
1,373 have zero gap and 1,782 have less than 50 ms. The parent predicts
350 exact zeros. It already knows the inventory chapters. Only the new
heads hold out the selection and check chapters. Development and locked
tracks stay out of fitting.

Project the two-sided sentence features to 96 units with SiLU and 25%
dropout. Condition duration predictions on this representation, speech
phone counts and the existing text-derived clock. Predict bounded log
word length changes (±0.4) and an additive gap change (±150 ms). Share
one-word budgets across adjacent commas and round as in the comma study.

* Continuous learns a single duration regression and three auxiliary
  targets. Use log length relative to 80 ms for the last left and first
  right vowel, and five times the log ratio of median voiced frequencies
  across the two. Require two voiced frames per vowel for the latter.
  Mask missing observations. Valid counts are 10,400, 10,386 and 9,344.
* Binary learns separate word budgets for linked and separated readings,
  with zero gap in the linked branch. Train with the observed class
  (gap below 50 ms) and use text logits alone to select the branch at
  playback. The separated branch may still predict a short gap.
* Acoustic adds the three auxiliary losses to Binary. No auxiliary target
  enters synthesis. Guarded reuses these fits and permits the linked
  branch only for parent gaps below 200 ms.

Use smooth L1 with transition 0.4 on component errors in 100 ms units
plus 0.35 times the same loss on their sum. Add binary cross entropy
where applicable and 0.5 times mean masked auxiliary smooth L1. Run
AdamW at 0.0015 with norm clipping at one and batches of 256 commas plus
neighbours. Seeds 709–712 and 713–716 gave 24 RTX 3060 fits of 3.05–3.49 s
each with both groups running concurrently. Trainer peak allocation
reached 159 MiB.

Average four logits before selection. Minimize total MAE plus 0.25 times
short-gap total MAE plus 250 ms per false connection divided by all
commas. A false connection predicts under 50 ms for a gap of at least
250 ms. Search thresholds 0.35, 0.5, 0.65 and 0.8. First-group total
validation MAE in ms at the selected threshold follows. Parent MAE is 100.68.

| Model | 10 | 25 | 50 | 100 | 200 | 400 | 800 | Selected steps, both groups |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Continuous |100.52|100.19|99.73|101.25|103.23|110.11|113.43|50 / 50 |
| Binary |101.24|107.10|103.98|110.14|112.41|120.27|121.07|10 / 10 |
| Acoustic |101.33|105.78|104.73|109.14|111.09|117.80|121.65|10 / 25 |
| Guarded |101.15|102.72|103.19|105.36|107.03|111.93|115.25|10 / 25 |

All discrete models selected 0.35 except second-group Acoustic and
Guarded at 0.5. The reserved inventory check shows sensitivity to seeds.

| Model | Total MAE (ms) | Zero hits / 258 | False links / 1,418 |
|---|---:|---:|---:|
| Inverted |104.53|62|10|
| Continuous |101.45 / 101.77|72 / 72|9 / 9|
| Binary |104.44 / 104.24|62 / 50|7 / 8|
| Acoustic |104.52 / 104.95|68 / 113|8 / 15|
| Guarded |104.52 / 105.03|68 / 112|8 / 15|

## Frozen playback

Freeze all controls, gains and waveforms from text before comparing
with the originals. Use seeds 709–712 for 64 passages and streaming,
713–716 for 109 further passages. Confirm that speech phone sequences
and unrelated punctuation gaps agree. Total includes both adjacent
words and the gap. Guarded and Acoustic give the same aggregate values.

| Measure | Inverted | Continuous | Binary | Acoustic |
|---|---:|---:|---:|---:|
| First 141 total MAE (ms) |105.96|107.48|113.01|112.69|
| Streamed 141 total MAE |106.56|108.41|113.88|113.63|
| Further 220 total MAE |119.75|116.23|123.75|125.25|
| Further 34 short total MAE |151.34|148.61|166.03|164.95|
| Further 25 shared-word total MAE |194.62|166.02|191.84|183.65|
| Further quiet interval MAE |95.18|96.27|97.64|100.18|
| First exact hits / zero predictions (15 actual) |0/0|0/0|1/1|2/2|
| Further exact hits / zero predictions (26 actual) |2/2|2/2|1/2|7/13|
| False links over 96 / 150 long gaps |2 / 1|2 / 1|1 / 1|1 / 2|

Continuous minus parent total MAE has passage bootstrap 95% intervals
[−2.68, 5.89] and [−8.36, 1.13] ms (10,000 draws, seed 463). The second
shared-word subset improves in 10 of 11 passages, interval [−42.96, −13.54].
On the further 2,905 words median errors move from 5.428 to 5.420 dB,
119.44 to 119.44 cents and 22.38 to 22.45 ms. These gains are too small
and inconsistent for a longer run.

## Listening and separate pronunciation fix

I listened to level-matched originals, parent and candidate, including
the largest timing wins and losses. Continuous gives “he's dead” and
“dawn” more space but still misses the dramatic change in register and
the softer reporting voice. “Direction” and “Reuben” sound drawn out.
Acoustic improves “we were, as we believed” from 152 ms long to 46 ms
short and the phrase sounds more connected. It rushes “yet, if you will”
and removes the 280 ms gap in “yet, if you are inclined”. The breath
after “alone with me” is missing in both readers. “And, by contrast”
loses Cori's hesitation. Long gaps are a proxy for breath risk. I checked
false links by ear without assuming all long gaps contain breaths.

On 24 new sentences I heard 48 anonymous pairs against Inverted.
Wins/losses/ties for Continuous were 2/4/6 full and 4/3/5 streamed.
For Acoustic they were 2/4/6 and 3/4/5. Identical PCM counted as ties
(1, 3, 0 and 1 pairs respectively). I initially preferred a side on two
identical pairs. These small margins are unreliable. The breath before
“she said” is prominent, repeated “I know” sounds too even and the
voice remains recognisable but less expressive. No clear clicks or
unintended loops. I heard both CPU WAVs. The streamed version waits
longer between sentences and both still isolate “was”.

In “like burnt meat” I heard “me”. Frozen phones confirmed /m iː/.
The UK dictionary gives equal weight 0.99 to that sequence and /m iː t/.
Among words spelled with final t, only “meat” had a selected pronunciation
with an equally weighted alternative consisting of the same phones plus
/t/. Restore it for that exact entry in neural clause mode, respecting
explicit variants and context decisions. This is a lexical fix identified
during development. No model was fitted to the recording. Evaluate it on
six new sentences separately. I chose the corrected reading in all four
blind “meat” pairs, including before a vowel and at sentence end. “Me”
and “meet” were identical controls. The model hash stays the same.
I also heard the contrast in CPU streaming with the default neural CLI.

## Reproduction

Use the lab environment and comma cache. For the original timing panels
use commit 6bd8251 with the modern-coda prompts from the next commit.
The current front end includes the pronunciation fix.

```bash
. local/env.sh
p=local/link-replay
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.link_data local/joins/data.pt "$p/data.pt"
python -m experiments.neural.link_trials "$p/data.pt" "$p/fit"
python -m experiments.neural.link_trials "$p/data.pt" "$p/repeat" --seeds 713 714 715 716
python -m experiments.neural.join_audit "$p/data.pt" "$p"/{fit,repeat}/{continuous,binary,acoustic,guarded}
for i in full stream confirm; do
  d=fit
  opts=()
  split=()
  if test "$i" = stream; then opts=(--stream); fi
  if test "$i" = confirm; then d=repeat; split=(--remainder); fi
  models=("$w/inverted" "$p/$d"/{continuous,binary,acoustic,guarded})
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "${opts[@]}" "${split[@]}"
  python -m experiments.neural.join_score "$p/$i" "${models[@]##*/}" "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" "${models[@]##*/}" "${split[@]}"
done
for i in fresh live; do
  d=fit
  opts=()
  prompt=modern-link
  if test "$i" = live; then d=repeat; opts=(--stream); prompt+=-repeat; fi
  for m in "$w/inverted" "$p/$d"/{continuous,acoustic}; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh continuous 9487604862238620792
live continuous 15799739467641955210
fresh acoustic 8838547136135668472
live acoustic 13406645669597399894
PAIRS
t='It was, in fact, the wrong address. We walked back.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/continuous" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/continuous" -o "$p/cpu-stream.wav"
# Run once with each front end, setting version to before and then after.
python -m experiments.evaluation.modern_readings "$p/$version" neural --prompts experiments/protocols/modern-coda.json --corpus "$w/dash-joins/four-books/clips.json"
python -m experiments.evaluation.listening_pairs "$p"/{before,after}/neural "$p/ab-coda" --seed 15453593951831931442
```
