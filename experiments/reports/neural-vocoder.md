# Adapting the neural waveform generator

Keep the original decoder for the CLI. Retain Detail for further comparisons.
Both seeds improved the energy profile and spectral dynamics. The listening
result was split. The larger gap is upstream. On the same eight sampled
validation batches the original generator gave 2.36 dB mean log-magnitude
error when supplied with recorded spectra and 6.64 dB when supplied with
predictions on aligned clocks. This diagnostic difference includes the
effects of timing, pitch, articulation and their interactions with decoding.
It is not an additive estimate of individual error sources.

## Training

Use the [Context](neural-context.md) text reader and the verified
[HiFi-GAN checkpoint](../../docs/control-lab.md). Freeze the reader, the initial
generator layers and the separate breath and pause models. Use the same
21,036 training and 687 validation clauses as the [spectral correction
experiment](neural-colour.md). Each training batch contains intact units
in a bucket of up to 512 frames, targeting 384 frames per update. Once
every four updates use recorded training spectra to preserve reconstruction.
Otherwise use text predictions at aligned durations. Measure the actual
generated waveform through the STFT and mel filters. Mask quiet regions,
three edge frames and padding.

Tail trains the last upsampling stage, its three residual blocks and the
output convolution (138,049 parameters). Pair also trains the preceding
stage (688,129 total). Minimize absolute log magnitude and smoothed
envelope error plus a quarter each of profile, RMS shape and gain error.
Detail uses the Pair layers and adds the error in average absolute spectral
movement per band at lags 1 and 8, plus half each of the distribution and
broad energy errors. Movement measures amount of change, not its direction.
Use BF16 generator convolutions and FP32 analysis, AdamW without decay,
gradient norm limit 1 and cosine learning rate from 0.000025 to 0.000002.
Select the lowest objective on eight fixed batches (seed 343) at steps
0, 10 and every 50. The saved checkpoint carries only changed generator
layers alongside Context. Loading it leaves the cached decoder unchanged.

| Variant | Step | Sampled magnitude dB at 0 / 50 / 250 | Seconds | Full magnitude | Full RMS shape | Full movement |
|---|---:|---|---:|---:|---:|---:|
| Original | 0 | 6.642 | — | 6.278 | 3.259 | 1.543 |
| Tail 343 | 200 | 6.642 / 6.576 / 6.558 | 14.3 | 6.206 | 3.014 | 1.611 |
| Tail 344 | 250 | 6.642 / 6.568 / 6.558 | 15.9 | 6.204 | 3.011 | 1.610 |
| Pair 343 | 250 | 6.642 / 6.542 / 6.523 | 16.0 | 6.170 | 2.944 | 1.611 |
| Pair 344 | 250 | 6.642 / 6.553 / 6.514 | 20.0 | 6.166 | 2.938 | 1.628 |
| Detail 343 | 250 | 6.642 / 6.615 / 6.626 | 16.7 | 6.254 | 2.934 | 1.352 |
| Detail 344 | 250 | 6.642 / 6.661 / 6.623 | 20.3 | 6.253 | 2.927 | 1.352 |

Full columns are mean errors in dB over all 687 aligned validation units.
Times include sampled scoring on RTX 3060 and exclude preparation and full
evaluation. Peak allocated memory was 1,730–2,030 MiB. Other render jobs
overlapped some fits. On the recorded-spectrum reconstruction diagnostic
Pair 344 reduced magnitude error to 2.25 dB and Detail 344 to 2.31 dB.

## Free readings

Freeze passage WAVs before opening development audio. Each comparison
covered all 859 words across 32 chapter-six passages. Word duration error
remained 30 ms. Two joint alignments yielded slightly different baselines.
The paired changes below average differences in passage medians.

| Reader | Pooled mel dB | Pitch cents | Improved mel passages | Paired mel change dB |
|---|---:|---:|---:|---:|
| Context, first alignment | 5.46 | 101.87 | — | — |
| Tail 343 | 5.39 | 101.87 | 22 | −.053 |
| Pair 343 | 5.40 | 101.27 | 25 | −.048 |
| Detail 343 | 5.41 | 100.39 | 21 | −.035 |
| Context, second alignment | 5.44 | 101.87 | — | — |
| Pair 344 | 5.40 | 101.87 | 20 | −.020 |
| Detail 344 | 5.40 | 101.87 | 20 | −.034 |

The 95% passage bootstrap intervals for Detail were [−.072, +.002] and
[−.067, −.0003] dB. Pitch changes were inconclusive. On active WAV audio,
both Detail seeds improved the power profile and level distribution on
all 32 passages. Mean errors fell from 2.681 and 2.016 to 2.190 and 1.689 dB
for Detail 344. These aggregate properties do not guarantee a natural voice.

## Listening

I preferred Tail 343 on 4/8 anonymous matched pairs, Pair 343 on 3/8,
Detail 343 on 5/8 and Detail 344 on 3/8 new prompts. Changes to sibilants
were subtle. Detail helped “sheets” but did not correct the weak question
intonation in “lift”. “Full” sounded close to “four” in both readings.
CPU and streamed Detail 344 on “steam” sounded similar with a longer
streaming tail. I heard no new clicks or loops.

In original-first triples I slightly preferred Detail 343 on 0059 (largest
mel gain) and 0006 (largest regression), and Context on 0102. Both rushed
“oblivion”, sounded less emphatic than Cori on “natural philosophy” and
shortened the pause after “nurses”. These are weak preferences from one
listener. Focus the next acoustic comparison on predicting spectral detail
from text before extending generator training.

## Reproduction

Use the [lab setup](../../docs/control-lab.md), existing test-context renders and
fresh directories. The first run cached the prepared reader outputs locally
and ran fitting and full scoring separately. The script combines the steps.

```bash
w=local/cori-speech
r="$w/voice-tail"
python -m experiments.neural.adapt_vocoder "$r"
for name in tail343 pair343 detail343 pair344 detail344; do
    python -m experiments.evaluation.reading_trials "$r/$name/attention.pt" "$w/test-$name"
done
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/voc-read" "$models" "$w"/test-{context,pair343,detail343,tail343}
python -m experiments.evaluation.reading_alignment "$w/voc-read2" "$models" "$w"/test-{context,pair344,detail344}
for run in "$w"/voc-read{,2}; do python -m experiments.evaluation.paired_readings "$run" test-context; done
python -m experiments.neural.colour_playback "$r/book" "$w"/test-{context,detail343,pair343,tail343} --seed 13762086069542634392
python -m experiments.neural.colour_playback "$r/book2" "$w"/test-{context,detail344,pair344} --seed 8054256707611874051
for name in context tail343 pair343 detail343; do
    folder="$r/$name"
    if [ "$name" = context ]; then folder="$w/context"; fi
    python -m experiments.evaluation.modern_readings "$r/new-$name" attention --models "$folder" --prompts experiments/protocols/modern-vocoder.json
done
for item in tail343:7677645810277412152 pair343:3126316529644186574 detail343:6588273403993848664; do
    name=${item%:*}
    python -m experiments.evaluation.listening_pairs "$r"/new-{context,$name}/attention "$r/blind-$name" --seed "${item#*:}"
done
for folder in "$w/context" "$r/detail344"; do
    python -m experiments.evaluation.modern_readings "$r/check-${folder##*/}" attention --models "$folder" --prompts experiments/protocols/modern-vocoder-check.json
done
python -m experiments.evaluation.listening_pairs "$r"/check-{context,detail344}/attention "$r/blind-detail344" --seed 2092527943013266226
python cori.py attention "A cloud of steam rose from the saucepan." --models "$r/detail344" -o "$r/steam.wav"
```
