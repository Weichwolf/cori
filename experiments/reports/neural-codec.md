# Predicting acoustic detail from the reader

Keep Inverted. We can represent much of the missing spectrum in 16 values
per frame. Predicting those values remains difficult. Matching the rate
of spectral change improves that statistic on every passage but degrades
word spectra and reduces the number of measurable voiced points.

## Aligned inventory experiment

Use the chapter split from [passage history](neural-history.md). Exclude
development and locked chapters, leave split 2 unused, and merge adjacent
intact clauses within sentences. Training uses 6,292 units (2,802,552
frames), checkpoint selection 1,427 (675,418). The frozen parent has
seen inventory chapters. Cache its 192 final normalized hidden values and
80 log mel predictions on aligned phones and durations. Discard measured
F0 and supply zero for the text prominence correction. This is a diagnostic
on natural timing. Only the later playback panels use fully predicted
pronunciations, durations and prominence.

Each network predicts a residual on the same 256-sample hop at 22,050 Hz.
Use a 128-channel projection and three gated convolution blocks with
dilations 1, 2 and 4. No target encoder runs at inference.

| Head | Output | Trainable parameters |
|---|---|---:|
| Direct | 80 mel corrections | 380,240 |
| Latent | 16 principal components of the uncentred mel residual | 371,984 |
| Codes | Four distributions over 64 prototypes each | 402,944 |

Seed 717 samples 262,144 training frames. Retain 208,832 with peak log
mel above −4.5. Compute the basis and run 24 GPU k-means iterations in
four interleaved groups of four components. The smallest final cluster
has 220 frames. A hard residual code takes 24 bits per frame, about
2.07 kbit/s excluding parent, basis and dictionaries. Playback mixes
prototypes by probability. Hard argmax at step 600 with seed 718 gives
0.799 aligned MAE against 0.679 for the soft estimate under Fit.

Train all three heads with seeds 718 and 719 under three losses, 18 fits
of 600 updates with nominal 6,144-frame batches. Use AdamW at 0.0007,
gradient norm cap 1, bfloat16 projections and no loss on padding.
Each run takes 3.23–6.57 seconds including selection, excluding data
preparation and dictionary fitting. Peak PyTorch allocation is 2,577 MiB.

* Fit minimizes absolute mel error with one quarter weight on quiet
  frames, plus 0.2 times absolute first-difference error. Codes also
  uses 0.1 times average cross entropy against the nearest prototypes.
* Motion adds 0.4 times spectral motion error. For each active band
  compare mean absolute changes over 1, 4 and 12 frames within a unit.
* Anchor adds 0.18 times motion error and 0.65 times mean squared departure
  from the parent. This follow-up tests whether smaller changes transfer.

Select by active MAE plus 0.4 times motion error. Aligned selection MAE
for seed 718 follows. Parent MAE is 0.694 and motion error 0.198.

| Loss and head | 25 | 100 | 300 | 600 | Motion at 600 | Steps 718 / 719 |
|---|---:|---:|---:|---:|---:|---|
| Fit Direct |.688|.679|.679|.677|.232|600 / 300|
| Fit Latent |.687|.681|.680|.679|.232|600 / 25|
| Fit Codes |.691|.681|.679|.679|.229|600 / 25|
| Motion Direct |.707|.695|.697|.692|.118|600 / 600|
| Motion Latent |.703|.697|.698|.693|.119|600 / 600|
| Motion Codes |.698|.694|.693|.691|.132|600 / 600|
| Anchor Direct |.691|.688|.687|.687|.176|600 / 600|
| Anchor Latent |.691|.689|.688|.688|.176|600 / 600|
| Anchor Codes |.692|.687|.685|.686|.182|600 / 600|

With measured residuals the continuous reconstruction reaches 0.320 and
the quantized reconstruction 0.394 on selection frames, averaged per unit.
These values use natural spectra. They cannot be obtained from text alone.

## How much survives the vocoder?

For a separate training-only diagnostic, draw 64 intact units of 200–640
frames with seed 721. Synthesize the same aligned readings with the frozen
vocoder, reanalyse each waveform and remove the average log level error
per active unit. Mean absolute natural-log mel errors follow.

| Vocoder input | Error |
|---|---:|
| Recorded mel | .265 |
| Parent | .704 |
| Parent plus measured continuous correction | .379 |
| Parent plus measured quantized correction | .429 |
| Motion Direct / Latent / Codes, seed 718 | .699 / .701 / .699 |

The representation retains useful information through synthesis. This
comparison cannot assign independent causal shares to the vocoder, text
model and alignment. In matched listening the reconstructions preserve
more of the lift in “everybody” and “certainly” and the breath after
“pit”. The quantized reading has a slight grain. Both depend on the
recording for these details.

## Free text-only readings

Freeze the parent controls and level envelopes from text. Replay each
head on those inputs with the same neural vocoder and breath path.
Complete all recordings for each comparison before opening the references.
The 64 first passages use 718, the 109 further passages 719. Anchor was a
follow-up on the same development panels. The locked evaluation is unused.

Each cell below gives first / further results. Word error is the median
level-adjusted distance across 1,869 / 2,905 words. Motion is measured
after vocoding, averaging per-band change discrepancies over frames
within 30 dB of each recording's peak mel power and then over passages.

| Reader | Word error (dB) | Motion error |
|---|---:|---:|
| Inverted |5.428 / 5.428|.147 / .152|
| Fit Direct |5.503 / 5.516|.162 / .169|
| Fit Latent |5.505 / 5.464|.163 / .157|
| Fit Codes |5.470 / 5.432|.159 / .153|
| Motion Direct |5.548 / 5.580|.093 / .093|
| Motion Latent |5.526 / 5.552|.094 / .093|
| Motion Codes |5.483 / 5.515|.105 / .100|
| Anchor Direct |5.454 / 5.459|.128 / .131|
| Anchor Latent |5.459 / 5.445|.128 / .132|
| Anchor Codes |5.449 / 5.462|.133 / .138|

Each Motion and Anchor head improves motion on 173/173 passages. Further
Motion Direct mean passage word error rises 0.161 dB, 95% paired bootstrap
interval [0.150, 0.172] with 10,000 draws and seed 720. Voiced support
falls from 20,816 to 19,670. On common voiced points median pitch error
rises from 117.82 to 119.44 cents. Duration remains 22.38 ms by design.
Anchor Direct limits the passage penalty to 0.034 dB [0.030, 0.038].
The movement statistic rewards variation even when misplaced.

## Listening

I heard 72 level-matched blind comparisons against Inverted on 24 fresh
texts. Counts give wins, losses and ties for each Motion head. All PCM
pairs differed. Full and streaming use different prompts and seeds.

| Head | Full | Streaming |
|---|---:|---:|
| Direct |5/4/3|8/2/2|
| Latent |3/6/3|5/4/3|
| Codes |4/4/4|4/5/3|

Direct sometimes makes the endings in “six” and “receipt” clearer.
The voice can become slightly rough. I heard no obvious clicks or loops.
“It's gone!” sounds restrained and “he whispered” does little to change
the delivery. CPU WAV and stdin streaming worked and I heard the longer
streamed gap after “switch”. These are single-listener judgments.

I also compared matched originals, parent and candidates including the
largest improvements and regressions. Motion Direct leaves “come into
the house” less animated and the reporting voice too similar. “Driver”
and “dreadfully emaciated” sound harder. Even the large movement gain on
“Alas” misses Cori's conspicuous rise on “then”. Fit Codes still stretches
“captain” and loses urgency on “anxious thoughts”. Anchor Direct is hard
to distinguish on “then I fancy” and “overcome by gloom”. Cori's breath
after “pit” remains stronger. These trials do not justify scaling this head.

A separate lexical issue emerged in “hush”. The UK dictionary ties FOOT
and STRUT, listing FOOT first. Match “hushed” for the exact default
entry while preserving explicit choices. On six independent prompts I
preferred the correction in all three affected pairs. “Hushed”, “bush”
and “push” gave identical PCM. The timing and acoustic panels predate
this fix.

## Reproduction

Use the lab environment and commit 2781752 for the original front end.
The later report and oracle scripts also work with those frozen outputs.

```bash
. local/env.sh
p=local/acode-replay
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.acoustic_data "$p"
python -m experiments.neural.acoustic_trials "$p/data.pt" "$p/fit"
python -m experiments.neural.acoustic_trials "$p/data.pt" "$p/motion" --motion .4
python -m experiments.neural.acoustic_trials "$p/data.pt" "$p/anchor" --anchor .65 --motion .18
python -m experiments.neural.acoustic_oracle "$p/data.pt" "$p/motion/718" "$p/oracle"
for i in full confirm; do
  seed=718
  split=()
  if test "$i" = confirm; then seed=719; split=(--remainder); fi
  python -m experiments.neural.cadence_data "$p/$i" --models "$w/inverted" "${split[@]}"
  python -m experiments.neural.acoustic_playback "$p/$i" "$p"/{fit,motion,anchor} --seed "$seed" "${split[@]}"
  for group in initial anchor; do
    models=({fit,motion}-{direct,latent,codes})
    if test "$group" = anchor; then models=(anchor-{direct,latent,codes}); fi
    python -m experiments.evaluation.rhythm_metrics "$p/$i" inverted "${models[@]}" "${split[@]}"
    python -m experiments.neural.acoustic_score "$p/$i" "${split[@]}"
    for f in word-metrics acoustic; do cp "$p/$i/$f.json" "$p/$i/$f-$group.json"; done
  done
done
for i in fresh live; do
  seed=718
  opts=()
  prompt=modern-acoustic
  if test "$i" = live; then seed=719; opts=(--stream); prompt+=-repeat; fi
  for m in "$w/inverted" "$p/motion/$seed"/{direct,latent,codes}; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i"/{inverted,"$m"}/attention "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh direct 15771207689619301208
fresh latent 14452407565797653536
fresh codes 470567122051470204
live direct 4131716372968671362
live latent 8598245844324807855
live codes 16236726529780743677
PAIRS
t='I pressed the switch. Nothing happened.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/motion/719/direct" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/motion/719/direct" -o "$p/cpu-stream.wav"
# Run once with each front end, setting version to before and then after.
python -m experiments.evaluation.modern_readings "$p/$version" neural --prompts experiments/protocols/modern-hush.json --corpus "$w/dash-joins/four-books/clips.json"
python -m experiments.evaluation.listening_pairs "$p"/{before,after}/neural "$p/ab-hush" --seed 14218434301310935528
```
