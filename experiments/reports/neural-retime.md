# Acoustic corrections on text-predicted durations

Retain Text as a candidate. I preferred it in 27 of 48 blind comparisons,
with 8 losses and 13 ties, across four seeds and 36 new prompts. The
recording comparisons show a small, consistent spectral regression and
less voiced support. Keep Inverted as default pending independent listening
and a more targeted test of the difference.

## Design

Take the first 512 and 128 multi-clause inventory passages by SHA-256 key
in the training and selection chapter sets from [passage history](neural-history.md).
Leave split 2, development and locked chapters out of fitting. The parent
has seen inventory chapters. Freeze controls from text with the deployed
pronunciation, timing, pitch and prominence models before reading targets.
All trials keep these predicted pronunciations. For each word require an
exact phone sequence match, then match repeated phones by position.
Exclude unmatched words, pauses and missing phone spans from target loss.
The parent preservation penalty still covers these valid input frames.

* Aligned replaces the lengths of matched phones with the recording
  lengths on the mel clock. Resample text pitch offsets by phone phase.
* Text keeps the predicted clock. Match each frame centre to the same
  fractional position in the aligned phone.
* Phase matches predicted voiced frames by rank among the reference
  voiced frames of that phone. Ignore predicted voicing without support
  and unvoiced frames landing on voiced targets.
* Wave adds gradients through the frozen HiFi-GAN decoder and log mel
  analysis on the first complete passage every fourth step. The additional
  masked loss has weight 0.4. No recorded F0 enters the predictor.
* Release reuses Text and applies its corrections only at final oral stops
  with a two-frame triangular crossfade. This follow-up was motivated by
  the stop results and uses the same development panels.

The text clock matches 281,893 of 310,752 speech frames for training and
71,449 of 79,564 for selection. Phase retains 268,538 and 67,958. Fit
the [direct residual network](neural-codec.md) at width 96 on four
complete passages per step with identical sample order across clocks.
Minimize absolute log mel error plus 0.12 times motion error and 0.45
times mean squared deviation from the parent. Exclude padding. Use AdamW
at 0.0006 with gradient norm cap 1. Select on the text clock by the
mean of the two target MAEs plus 0.12 times motion error and 0.02 times
absolute deviation from the parent. The first column of the validation
diagnostic (phone phase MAE) starts at 0.74794 for Inverted.

| Training | Seed | 10 | 30 | 80 | 160 | 320 | Selected | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned |722|.74763|.74432|.74294|.74048|.73957|320|4.75|
| Text |722|.74713|.74353|.74100|.73860|.73833|160|4.34|
| Phase |722|.74698|.74336|.74115|.73847|.73860|160|3.29|
| Wave |722|.74673|.74437|.74166|.73828|.73815|160|27.87|
| Aligned |723|.75144|.74639|.74157|.74099|.73952|320|2.34|
| Text |723|.75204|.74473|.73953|.73912|.73855|320|2.28|
| Phase |723|.75167|.74459|.73964|.73916|.73858|320|1.98|
| Wave |723|.75369|.74569|.73990|.73873|.73785|320|23.20|
| Text |724|.74759|.74326|.74049|.73880|.73776|320|3.81|
| Text |725|.74637|.74460|.73972|.73656|.73863|160|2.53|

RTX 3060 peak allocation was 1,158 MiB without waveform loss and
6,596 MiB with it. Some rendering ran concurrently. Times exclude caching.

## Playback on development tracks

Freeze parent controls and gains from text alone, then synthesize every
candidate with those inputs before reference scoring. The first 64 passages
use seed 722 and the further 109 use 723. The two groups have 1,869 and
2,905 words. Pitch uses the common voiced support within each comparison.
Release was scored separately. Each cell lists first / further results.

| Reader | Median word mel (dB) | Voiced points | Motion error | Stop MAE (dB) |
|---|---:|---:|---:|---:|
| Inverted |5.428 / 5.428|13852 / 20816|.14653 / .15218|6.170 / 5.714|
| Aligned |5.448 / 5.465|13544 / 20431|.13506 / .13980|6.097 / 5.639|
| Text |5.462 / 5.459|13579 / 20439|.14251 / .14636|6.130 / 5.628|
| Phase |5.459 / 5.467|13555 / 20407|.14442 / .14889|6.131 / 5.613|
| Wave |5.456 / 5.467|13583 / 20491|.14640 / .15018|6.128 / 5.617|
| Release |5.429 / 5.428|13847 / 20770|.14614 / .15145|6.161 / 5.710|

Text raises mean passage word error by 0.036 dB on each panel. The
95% passage bootstrap intervals are [0.028, 0.044] and [0.031, 0.042]
(10,000 draws, seed 720). Median pitch changes from 112.95 to 111.73
cents and remains 119.44 on the further panel. Median duration errors
remain 20.68 and 22.38 ms. The stop measure compares peak 10 ms power
at 2.5–7 kHz in the final 60 ms relative to word power, on 498 and
738 matched final stops. This is a proxy for release strength. Text
minus parent intervals are [−0.11, 0.03] and [−0.17, −0.01] dB
(10,000 passage resamples, seed 463). Gating alone loses most of the gain.

## Listening

I compared anonymous active-level matched pairs with Inverted. The first
two sets use 12 fresh prompts each. After the Text result, I repeated
with two more seeds on the same 12 additional longer prompts. All pairs
differed in PCM. This is a single listener with repeated texts.

| Candidate | Full 722 | Streamed 723 | Full 724 | Full 725 |
|---|---:|---:|---:|---:|
| Text wins / losses / ties |7/1/4|5/3/4|7/3/2|8/1/3|
| Wave |3/6/3|3/5/4| | |
| Release |3/2/7|2/4/6| | |

Text sometimes sounds clearer around “click”, “desk” and “check”.
The differences are small. “Stop!” and “Quick!” still lack urgency,
and “he whispered” stays close to the ordinary speaking voice. No clear
clicks or unintended loops. Both CPU Wave WAVs were intelligible with a
longer streaming pause after “back”.

I compared active-level matched original, Inverted and candidate triads
including the largest word regressions. Text keeps the voice recognisable,
but “nor did I know” loses Cori's trailing breath. “Clearer again, and
nearer” lacks the rise and final separation. The pause after “double
existence” stays long. “Dreadfully emaciated” sounds laboured. “Pit”
has a weaker inhale. Wave sounds smoother and less expressive than the
original around “anxious thoughts”. Extra waveform training is costly and
does not address these errors.

On the longer prompts I heard /riːd/ in “check I'd read it correctly”.
The default front end now handles a few strong past-perfect and conditional
cues for contracted auxiliaries, leaving ambiguous cases to the trained
context model. In a separate eight-pair test I preferred all five changed
readings. Three controls were identical. The acoustic study predates this
change. These rules cannot resolve every use of “I'd read”.

## Reproduction

Use the lab environment and commit e0b73a8 for the acoustic comparisons.

```bash
. local/env.sh
p=local/retime-replay
w=local/cori-speech
mkdir "$p"
for j in 0 1 2; do python -m experiments.neural.retime_freeze "$p/x$j.pt" "$j"; done
python -m experiments.neural.retime_data "$p"
python -m experiments.neural.retime_trials "$p"
python -m experiments.neural.retime_trials "$p" --seeds 724 725 --modes text
for i in full confirm; do
  seed=722
  split=()
  if test "$i" = confirm; then seed=723; split=(--remainder); fi
  python -m experiments.neural.cadence_data "$p/$i" --models "$w/inverted" "${split[@]}"
  python -m experiments.neural.acoustic_playback "$p/$i" "$p/fit" --seed "$seed" --modes aligned text phase wave release "${split[@]}"
  for group in first release; do
    names=(inverted fit-{aligned,text,phase,wave})
    if test "$group" = release; then names=(inverted fit-release); fi
    python -m experiments.evaluation.rhythm_metrics "$p/$i" "${names[@]}" "${split[@]}"
    python -m experiments.neural.retime_stops "$p/$i" "${split[@]}"
    python -m experiments.neural.acoustic_score "$p/$i" "${split[@]}"
    cp "$p/$i/word-metrics.json" "$p/$i/$group.json"
  done
done
for i in fresh live check; do
  prompt=modern-retime
  opts=()
  models=("$p/fit/722"/{wave,text,release})
  if test "$i" = live; then
    opts=(--stream)
    prompt+=-repeat
    models=("$p/fit/723"/{wave,text,release})
  elif test "$i" = check; then
    prompt+=-check
    models=("$p/fit"/{724,725}/text)
  fi
  for m in "$w/inverted" "${models[@]}"; do
    name=${m##*/}
    if test "$i" = check && test "$name" = text; then name=$(basename "$(dirname "$m")"); fi
    python -m experiments.evaluation.modern_readings "$p/$i/$name" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh text 4401826757449561341
live text 16080687841748085806
fresh wave 14997205488412664240
live wave 8101603776469748563
fresh release 5700079100341427444
live release 11140708612662225297
check 724 18056197944773161525
check 725 12939539932581333319
PAIRS
t='She shut the gate and walked back. It was dark.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/723/wave" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/723/wave" -o "$p/cpu-stream.wav"
# Use the new prompts with both front ends, setting version to before and after.
python -m experiments.evaluation.modern_readings "$p/$version" neural --prompts experiments/protocols/modern-contracted-read.json --corpus "$w/dash-joins/four-books/clips.json"
python -m experiments.evaluation.listening_pairs "$p"/{before,after}/neural "$p/ab-read" --seed 17056160810615684913
```
