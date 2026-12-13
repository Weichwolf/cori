# Separate magnitude and phase adaptations for Cori

The [reader-conditioned Vocos experiment](neural-vocos-reader-conditioning.md)
reduced the error in strongly voiced harmonicity and increased the
word mel distance. Vocos predicts the log magnitudes and phases of
Fourier coefficients in one linear layer. Changing either half can
affect the spectrum of the reconstructed audio after overlap-add.
Recent work identifies phase modelling as a limitation of Vocos.
[Vocos](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6db0903efdfe9b1bbafb015c10990b78-Abstract-Conference.html) · [AudioLabs phase reconstruction study](https://audiolabs-erlangen.de/resources/NLUI/2026-IWAENC-vocoder)

## Fit

Use the same 191 fitting passages and 52 inner passages, the same
combined reader, and the same recorded and reader-predicted mel
mixture as the earlier fit. Train magnitude or phase starting from
the pinned Vocos weights. The opposite half receives zero gradients
and no weight decay. Check the frozen rows against the starting
tensors. Each arm updates 263,169 coefficients across the weight
and bias, with the shared backbone frozen.

Use 1,200 updates and the same matched whole-passage draws at
seeds 853 and 854. Both runs use the earlier mel, spectrum,
harmonic balance and level objectives. Each selects the 1,200-step
endpoint on the average of both inner input scores. The fits take
7.94–8.05 GPU seconds, excluding feature extraction, with a peak
allocation of 1,025 MiB. The earlier jointly adapted projections
provide the matched full-capacity comparisons.

## Inner reconstruction

The table reports reconstruction from acoustic predictions with
aligned input timing and reference prosody. The three metrics are
in natural-log units. Pairs list seeds 853 and 854.

| Projection fit | Log mel MAE | Log magnitude MAE | Harmonic balance MAE |
| --- | ---: | ---: | ---: |
| Parent | .50481 | .64010 | .36344 |
| Joint | .49436 / .49466 | .62194 / .62177 | .30923 / .31034 |
| Magnitude | .49645 / .49675 | .62538 / .62521 | .31888 / .31931 |
| Phase | .50241 / .50248 | .63278 / .63283 | .34187 / .34259 |

Also take each earlier jointly fitted tensor and substitute just its
magnitude rows or just its phase rows into the original projection.
Run the original, swapped and independently fitted heads on the same
52 inner passages. With reader-predicted input, the median F0 error is
14.74 cents for the parent, 14.58–14.61 cents for the magnitude swap,
14.22–14.29 cents for the phase swap, and 14.09–14.13 cents with both.
The independently fitted magnitude and phase arms reach 14.53–14.54
and 14.19–14.31 cents. The 13,064 shared F0 points use the aligned
reference prosody at the input.

On 10,789 shared strongly voiced points, median absolute Praat HNR
error is 2.507 dB for the parent, 2.451–2.454 dB for the magnitude
fit, 2.433–2.449 dB for the phase fit and 2.425–2.435 dB for the joint
fit. The harmonic balance objective and the measured HNR rank the
two isolated fits differently in this reconstruction diagnostic.

## Text-only evaluation

Freeze the seven readers on eight previously unscored
[Seacole paragraphs](../protocols/seacole-vocos-projection-parts.json)
from chapter XIX. The 895 words contain no twelve-word sequence from a
fitting transcript. All eight align after the reference track
is retrieved. Reuse the existing 12 Scarlet Letter and six scored
Secret Agent passages. The waveform manifest, phone controls and gain
envelopes verify for each reader. The four selectively fitted checkpoints
also preserve their frozen projection rows byte for byte.

Average within passages over the two seeds. The table gives mean
absolute error changes against the pinned Vocos parent in dB.

| Panel | Metric | Joint | Magnitude | Phase |
| --- | --- | ---: | ---: | ---: |
| Seacole | Log mel distance | +.016 | +.017 | −.019 |
| | Strongly voiced HNR error | −.177 | −.143 | +.010 |
| Scarlet Letter | Log mel distance | +.052 | +.052 | −.013 |
| | Strongly voiced HNR error | −.220 | −.154 | −.031 |
| Secret Agent | Log mel distance | +.015 | +.018 | +.002 |
| | Strongly voiced HNR error | −.158 | −.085 | −.037 |

The phase fit's change in mel distance is −.019 dB [−.023, −.016]
on the new Seacole panel, −.013 dB [−.017, −.010] on Scarlet Letter
and +.002 dB [−.002, +.005] on Secret Agent. These descriptive 95%
intervals resample passages. The eight fresh passages share one
chapter. The magnitude fit reproduces most of the joint fit's
harmonicity gain and approximately its full increase in mel error.

The [broad spectral anchor](neural-vocos-band-anchor.md) reduces
that spectral cost in a follow-up magnitude fit.

The phase fit's pooled Seacole mel medians are 5.301 and 5.296 dB,
with F0 error of 86.58 cents on 5,999 shared measurements. The parent
medians are 5.305 dB and 87.68 cents. Median word duration error is
22.79 ms for every reader. Secret Agent's median F0 is 119.44 cents
for all readers. Lowering the spectral distance below 5 dB remains
open on every panel.

Export original-first, level-matched examples for the largest phase
spectral improvement (`719-022`), the largest magnitude HNR gain
(`719-024`) and the largest magnitude spectral regression
(`719-002`). Two new contemporary prompts have shuffled pairs
for both isolated fits. Direct listening audio was unavailable to
the reviewer.

The seed 853 magnitude fit produced a 2.53-second standalone 22.05 kHz
mono WAV on four CPU threads. It emitted PCM in 3.47 seconds before the
next sentence or EOF. The delayed and immediate inputs yielded the
same 249,856 PCM bytes.

## Reproduction

Use the pinned decoder and combined reader from the
[reader conditioning study](neural-vocos-reader-conditioning.md).

```bash
. local/env.sh
r=local/vocos-projection-parts
prior=local/vocos-reader-conditioning
b=local/cori-speech/catalog-92/sources/seacole
p=experiments/protocols/seacole-vocos-projection-parts.json
parent=local/combined-readers/models/combined-573.pt
mkdir -p "$r"
python -m experiments.neural.vocos_harmonics "$r/fit" --parent "$parent" \
    --reader-inputs --split-projection --steps 1200 --seeds 853 854
models=(--model parent "$parent")
for seed in 853 854; do
    models+=(--model "joint-$seed" "$prior/fit/reader-$seed/attention.pt")
done
for arm in magnitude phase; do
    for seed in 853 854; do
        models+=(--model "$arm-$seed" "$r/fit/$arm-$seed/attention.pt")
    done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book seacole "$b" --development 19
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/seacole-frozen" "$r/seacole-scored" --edition seacole --protocol "$p" \
    --accents --harmonics --gaps --whisper-model "$asr/small-en"
```

The Scarlet Letter and Secret Agent comparisons use the
[earlier protocols](neural-vocos-reader-conditioning.md#text-only-readings)
and their `--aligned-reference` folders. The parent and joint outputs
can be reused from the verified manifests for those passages.
