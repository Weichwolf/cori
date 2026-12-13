# Calibrating pitch at different time scales

Select Balance 348 on top of [Learned](neural-forms.md). It adds four
numbers to the two frozen phrase encoders. The combined evidence supports
a small improvement in the acoustic measurements. The listening comparisons
remain inconclusive. The independent test chapters remain sealed.

## Joint encoder training

Start with the [joined sentence setup](neural-resets.md), 9,559 training
sequences and 311 validation sequences with aligned phone lengths. Shape
adds 0.85 times the one-dimensional Wasserstein distance between voiced
log-pitch distributions to frame MAE. Sorting predicted and target values
independently within each sequence gives equal mass to each voiced frame.
Motion adds 0.4 times the sum of absolute interval errors at 8, 24, 64 and
128 frames, normalized by total voiced frames. Select by validation MAE
plus half the distribution error. Both metrics use cents.

| Full encoder run | MAE at step 0 / 400 / 800 | Selected step | Selected distribution error | GPU seconds |
|---|---|---:|---:|---:|
| Shape 348 | 150.95 / 152.22 / 151.67 | 0 | 95.05 | 21.78 |
| Motion 348 | 150.95 / 151.26 / 150.03 | 0 | 95.05 | 20.93 |
| Shape 349 | 150.95 / 150.97 / 150.70 | 600 | 95.21 | 20.73 |
| Motion 349 | 150.95 / 149.86 / 149.27 | 600 | 97.30 | 29.48 |

Peak allocation was 1,678 MiB per run. Some jobs overlapped. Motion 349
reached 148.73 cents at step 600, but both updated readers compressed
pitch range and increased pitch errors in text-only playback.

## Calibrating the frozen reader

Use the [predicted word clock](neural-predicted-clock.md) on 6,824 training
and 215 validation passages. The four validation tracks remain 5, 110, 211
and 326. Freeze predicted speech controls before loading recorded pitch.
The estimated pitch and voicing are the only inputs to the correction.
Compute three voicing-weighted moving averages of log pitch with windows
of 9, 31 and 99 frames (about 104, 360 and 1,149 ms). Subtract successive
averages starting with raw pitch and ending with the passage mean. Four
learned gains scale these differences before addition to the original log
pitch. The final decoder and duration prediction remain frozen.

Optimize four settings together with identical batches on CUDA. Use Adam,
1,200 steps, 16,384-frame target batches, cosine decay from .015 to .0005
and gains clipped to [−.5, .8]. Optimize MAE plus a penalty on absolute
error in passage standard deviation, weighted by voiced length. Each
setting has its own gains. The two seeds use different batches. The
validation metrics below use mapped voiced frames in cents. The reference
weighted mean within-passage standard deviation is 295 cents.

| Setting | Penalty | MAE 348 / 349 | Spread MAE 348 / 349 | Spread 348 / 349 |
|---|---:|---:|---:|---:|
| Learned | 0 | 180.30 / 180.30 | 84.01 / 84.01 | 214.79 / 214.79 |
| Point | 0 | 178.36 / 178.37 | 112.86 / 112.86 | 182.56 / 182.56 |
| Balance | .5 | 180.64 / 180.44 | 76.50 / 77.33 | 225.04 / 223.84 |
| Span | 1 | 182.92 / 182.68 | 69.31 / 69.91 | 236.13 / 235.11 |
| Wide | 2 | 185.11 / 185.02 | 64.91 / 65.08 | 244.59 / 244.21 |

Point shrank the spread even further. Balance 348 learned corrections
of −.416, +.235, +.082 and +.014 from fast to slow. This attenuates
fast changes and lifts movements over roughly a syllable.

## Text-only chapter six

Freeze 32 readings per variant before joint alignment. Each matched 859
words with a 30 ms median absolute duration error. Span measures the median
90th minus 10th percentile F0 within passages. Reset measures median pitch
change across 76 shared boundaries. Both use cents.

| Reader | Median mel dB | Median pitch error cents | Span | Reset |
|---|---:|---:|---:|---:|
| Original | — | — | 743 | 622 |
| Learned | 5.36 | 101.27 | 602 | 591 |
| Shape 349 | 5.35 | 103.70 | 576 | 549 |
| Motion 349 | 5.33 | 104.96 | 579 | 528 |
| Balance 348 | 5.31 | 98.95 | 629 | 621 |
| Balance 349 | 5.32 | 98.95 | 622 | 620 |
| Span 348 | 5.33 | 100.10 | 665 | 651 |
| Wide 348 | 5.34 | 101.27 | 689 | 669 |

Balance 348 improved 18 passage mel medians and 20 pitch medians. Mean
paired changes and descriptive 95% bootstrap intervals were −.043 dB
[−.089, −.003] and −1.41 cents [−3.68, +1.02]. Span improved both
metrics on 22 passages each and had a stronger mean paired pitch reduction
of 3.30 cents [0.41, 6.09]. Balance was more consistent across the two
pooled targets and preserved the typical reset. These development readings
have been reused for selection, so the 100-cent result needs independent
confirmation.

## Listening

I compared randomized, level-matched pairs before revealing the order.
On ten fresh prompts, Balance 348 won three (wrong, return, soft) with
two ties, Span 348 won six and Wide 348 won four. The follow-up used
eight new cases, first Span 349 (two wins, one tie), then Balance 349
(three wins, one tie). Both versions of “You sent the invitation to
everyone?” lacked a convincing sense of surprise. On eight longer
two-sentence readings, Balance 348 won four (rain, light, car and mouse).
The differences were subtle, with small improvements in emphasis and
occasional exaggerated peaks. Repeated listening to the same prompts
and a single listener limit interpretation. There is no clear listening
win for the new default.

In chapter six I heard the original first and the two synthetic readings
in random order. I preferred Balance 348 on 0062 and 0018, despite the
latter's largest pitch regression, and Learned on 0020 despite its worse
spectral distance. In 0062, Cori's pause after “light” and the lift into
“my father” were still missing. The breath after “mind” was plausible.
Both readers rushed “and after the interment” and blurred “herself”.
Voice colour is close in places, but the recorded reader has much more
variety in intensity and emphasis. No obvious clicks or loops in these
comparisons.

## Rebuild

Use the [lab environment](../../docs/control-lab.md), fresh local directories and
the previous Learned checkpoint. Reuse existing frozen test-learned WAVs.

```bash
w=local/cori-speech
base="$w/forms2/learned/attention.pt"
python -m experiments.neural.phrase_tuning "$w/range" --shape "$base" --seeds 348 349
python -m training.fit.contour_trials "$base" "$w/bands"
for name in shape349 motion349 balance348 balance349 span348 wide348; do
    folder="$w/bands"
    if [[ "$name" = shape* || "$name" = motion* ]]; then folder="$w/range"; fi
    python -m experiments.evaluation.reading_trials "$folder/$name/attention.pt" "$w/test-$name"
done
python -m experiments.evaluation.reading_alignment "$w/contour-read" "$MFA_ROOT_DIR/pretrained_models" \
    "$w"/test-{learned,shape349,motion349,balance348,balance349,span348,wide348}
python -m training.fit.phrase_resets "$w/contour-read"
python -m experiments.evaluation.paired_readings "$w/contour-read" test-learned
python -m experiments.neural.colour_playback local/balance-book "$w"/test-{learned,balance348} --seed 2698961715919355448
for suffix in '' -check -long; do
    prompts="experiments/protocols/modern-contour$suffix.json"
    output="local/contour-pairs$suffix"
    python -m experiments.evaluation.modern_readings "$output/base" attention --models "$w/forms2/learned" --prompts "$prompts"
    case "$suffix" in
        '') trials="balance348/11162313652093480405 span348/4990792364479299802 wide348/16115329083564971924" ;;
        -check) trials="span349/16319218102972908567 balance349/9834288763719272342" ;;
        -long) trials="balance348/11389291672080596839" ;;
    esac
    for trial in $trials; do
        name=${trial%/*}
        python -m experiments.evaluation.modern_readings "$output/$name" attention --models "$w/bands/$name" --prompts "$prompts"
        python -m experiments.evaluation.listening_pairs "$output"/{base,"$name"}/attention "$output/blind-$name" --seed "${trial#*/}"
    done
done
cp "$w/bands/balance348/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/contour-stream --prompts experiments/protocols/modern-contour-long.json
```

## Playback and dictionary follow-up

The long prompt “There was no reply” sounded like “repli” in both readers.
The UK dictionary gives a different stem from replied and replies. After
the comparison, correct that specific entry to /ɹ ɪ p l aj/. I heard the
expected diphthong on CPU and CUDA and checked both inflections on CPU.
The long prompt now differs on rerun. Chapter six contains no affected word.

The measured checkpoint used the text frontend at d38c6da. Rebuilding after
the correction changed 4,264,212 predicted frames to 4,264,221. The maximum
absolute gain change for Balance 348 was 0.000063 and both held errors were
unchanged to two decimal places. Keep the original measured gains locally.

The CLI streamed the 16 sentences as 50.07 seconds of speech in 6.61 seconds
including startup. Cold first output took 2.97 seconds. Warm median first
chunk took 39.5 ms and warm real-time factor was .064. Peak decoder block
error was 2.41 PCM units compared with full sentence decoding.
