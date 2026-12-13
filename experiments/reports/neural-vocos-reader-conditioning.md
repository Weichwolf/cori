# Vocos fitted on the reader's acoustic predictions

The [earlier Vocos adaptation](neural-vocos-harmonics.md) improved
reconstruction from measured spectra and regressed on text-only
readings. Training a vocoder on acoustic predictions can account for
this input mismatch. [UnivNet](https://www.isca-archive.org/interspeech_2021/jang21_interspeech.html)
used that approach with a different decoder.

Use the previous chapter split and complete passages of 90–650 frames.
It supplies 191 fitting passages (1,022.53 s) and 52 inner passages
(280.90 s) from the original inventory. Take waveform targets from the
verified recordings at 22.05 kHz. Use the combined reader at seed 573.
Predict mel from the aligned phrase text and the aligned phone and word
clock. Supply measured pitch, voicing and energy deterministically to
keep the acoustic prediction on that recording's time and pitch grid.
The reader weights and Vocos backbone are frozen.

The recorded arm uses measured mels at every update. The reader arm
uses predictions for two of every three updates and measured mels for
the remainder. Fit the same 526,338 projection coefficients with the
same mel, spectrum, harmonic balance and level losses in both arms.
Use 1,200 updates and the same whole-passage draws at seeds 853 and 854.
Choose an endpoint by the mean of the two inner conditioning scores.
All four select step 1,200, taking 7.86–8.01 GPU seconds per fit after
feature extraction. Peak allocation is 1,025 MiB.

## Reconstruction

The inner spectral and harmonic balance losses are in natural-log
units. Each pair lists seeds 853 and 854.

| Inner input and metric | Parent | Recorded fit | Reader fit |
| --- | ---: | ---: | ---: |
| Recorded mel MAE | .20491 | .19343 / .19349 | .20275 / .20273 |
| Predicted mel MAE | .50481 | .49972 / .49974 | .49436 / .49466 |
| Predicted log magnitude MAE | .64010 | .62821 / .62836 | .62194 / .62177 |
| Predicted harmonic balance MAE | .36344 | .36640 / .36576 | .30923 / .31034 |
| Predicted median Praat HNR error, dB | 2.509 | 2.441 / 2.437 | 2.425 / 2.437 |
| Predicted median F0 error, cents | 14.74 | 14.57 / 14.53 | 14.16 / 14.10 |

Praat reanalysis uses 13,082 shared pitch points and 10,801 shared strongly
voiced HNR points with predicted input. The improvement in the harmonic
balance objective is larger than the difference in measured HNR between
the two fits. Pitch and HNR reconstruction use the same inner passages
that supply checkpoint selection.

## Text-only readings

Freeze five readers with identical text-derived phone frames and gain
envelopes. The decoder projection is the only trained difference. The
[new Seacole panel](../protocols/seacole-vocos-reader.json) contains twelve
paragraphs from sections XVI and XVIII and 1,186 words. No twelve-word
sequence appears in the fitting transcripts. Retrieve and align those
recordings after verifying the frozen manifests. For Scarlet Letter
and Secret Agent, reuse the references from the
[streamed pause study](neural-streamed-pauses.md).

| Panel | Metric | Parent | Recorded fit 853 / 854 | Reader fit 853 / 854 |
| --- | --- | ---: | ---: | ---: |
| Seacole, 12 passages | Word mel error, dB | 5.287 | 5.302 / 5.307 | 5.334 / 5.341 |
| | F0 error, cents | 85.51 | 86.58 / 85.86 | 85.86 / 85.86 |
| | HNR error on strong voiced points, dB | 3.761 | 3.774 / 3.768 | 3.606 / 3.584 |
| Scarlet Letter, 12 passages | Word mel error, dB | 5.418 | 5.432 / 5.431 | 5.477 / 5.477 |
| | F0 error, cents | 97.84 | 98.95 / 98.95 | 97.84 / 97.84 |
| | HNR error on strong voiced points, dB | 3.736 | 3.689 / 3.690 | 3.581 / 3.586 |
| Secret Agent, 6 passages | Word mel error, dB | 5.579 | 5.592 / 5.590 | 5.603 / 5.595 |
| | F0 error, cents | 119.44 | 119.44 / 119.44 | 119.44 / 119.44 |
| | HNR error on strong voiced points, dB | 3.702 | 3.691 / 3.740 | 3.536 / 3.534 |

The table pools measurements and reports medians. Median word duration
errors are 22.29, 23.68 and 24.07 ms, respectively. On Seacole, Scarlet
Letter and Secret Agent, mean passage HNR error against the parent drops
by .202, .222 and .159 dB after averaging the two reader fits within
each passage. Relative to the matched recorded fit, the changes are
−.139 dB [−.176, −.096], −.155 dB [−.185, −.125] and
−.125 dB [−.159, −.087], from descriptive 95% passage bootstraps.
Mean passage mel error increases by .021, .052 and .015 dB against
the parent. The 30 dB quiet-time diagnostic on Seacole increases from
344 to 346–349 ms of mean absolute error.

The Seacole examples include `718-001`, with the largest reduction in
harmonicity error, and `716-021`, with the largest spectral regression.
Original-first, level-matched takes include the parent and both seed 853
fits. Two contemporary prompts have blind, level-matched comparisons.
Direct listening audio was unavailable to the reviewer. The waveform
measurements establish a trade-off for an audition.

The [separate projection fits](neural-vocos-projection-parts.md)
associate most of that trade-off with the magnitude adaptation.

The seed 853 reader fit produced a standalone 22.05 kHz mono WAV on
four CPU threads. With stdin open it produced the first PCM in 4.17 s
before the second sentence was sent. Its 276,480 output bytes matched
the result with both sentences provided at startup.

## Reproduction

Use the pinned assets from the [Vocos setup](neural-vocoder-alternatives.md)
and the earlier [combined reader](neural-combined-readers.md).

```bash
. local/env.sh
r=local/vocos-reader-conditioning
b=local/cori-speech/catalog-92/sources/seacole
p=experiments/protocols/seacole-vocos-reader.json
parent=local/combined-readers/models/combined-573.pt
mkdir -p "$r"
python -m experiments.neural.vocos_harmonics "$r/fit" \
    --parent "$parent" --reader-inputs --steps 1200 --seeds 853 854
models=(--model parent "$parent")
for mode in recorded reader; do
    for seed in 853 854; do
        models+=(--model "$mode-$seed" "$r/fit/$mode-$seed/attention.pt")
    done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book seacole "$b" --development 16 18
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/seacole-frozen" "$r/seacole-scored" --edition seacole --protocol "$p" \
    --accents --harmonics --gaps --whisper-model "$asr/small-en"
```

Use the earlier protocols and `--aligned-reference` folders for the
Scarlet Letter and Secret Agent rerenders.
