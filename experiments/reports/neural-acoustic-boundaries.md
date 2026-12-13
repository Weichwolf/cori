# Acoustic decoder continuation on predicted phone clocks

Fine-tune the existing decoder on the 512 fitting and 128 inner passages from
[the text-clock study](neural-retime.md). Freeze text controls before reading
acoustic targets. Require an exact whole-word pronunciation to match phone
spans. Interpolate recorded log mels by fractional position inside each phone.
Mark a four-frame region around consecutive phone matches without a gap.
The cache contains 279,875 fitting and 71,023 inner matched speech frames.
Of these, 143,235 and 36,812 are near marked boundaries.

Freeze the duration, voicing, energy and pitch networks and the conditioning
projection. Head trains the output normalization and linear layer
(15,824 parameters). Back also trains the five acoustic residual blocks
(1,125,584 parameters). Both match raw log mels and level-normalized
envelopes, with a penalty for departing from the original decoder and
extra weight outside the supervised spans. Join uses the Back architecture,
adds a weighted two-frame spectral change loss near the boundaries, and
backpropagates through Vocos and mel reanalysis on one of four passages
every fourth update. The checkpoints add no inference layers.

Use seeds 873 and 874, 480 AdamW updates, four complete passages per update,
a 0.00005 learning rate, and gradient norm cap one. Select on matching inner
losses with a penalty for the size of the change. All first-run fits selected
step 480. GPU times are 2.62–6.40 s per arm and seed on the RTX 3060, excluding
feature extraction. Peak allocation was 1,136 MiB. The three selected seeds
are 873, 874 and 874. Repeating Wave-based Join changes its learned weights
and selected inner errors. The audio evaluation uses the original run.

| Inner validation | Frame mel error | Smoothed envelope error | Boundary motion error |
| --- | ---: | ---: | ---: |
| Parent | .72709 | .32038 | .47916 |
| Head | .71530 | .31751 | .47531 |
| Back | .70743 | .31579 | .47128 |
| Join | .70775 | .31557 | .46859 |

## Text-only evaluation

Compare base, Intervals pitch, and the three continuations over the same
Intervals pitch predictor. Freeze all 80 waveform renders and controls on
[16 paragraphs in The Scarlet Letter](../protocols/scarlet-letter-acoustic-boundaries.json)
before downloading archive sections 13 and 24. The pitch-matched readers
have bit-identical input controls and gain envelopes. Twelve paragraphs
pass anchoring and alignment, with 837 words and 5,272 shared voiced points.
Word duration error is 24.49 ms for every reader.

For the waveform boundary metric, match words by full phone sequence.
Keep consecutive phones of at least 28 ms on each clock and a gap of at most
15 ms. Compare signed spectral change from two measurements 12 and 24 ms
before the boundary to two after it. These are acoustic comparisons on
941 boundaries, of which 750 join a vowel and a consonant.

| Reader | Word mel dB | F0 cents | Boundary motion dB | Vowel–consonant motion dB | HNR error dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 5.826 | 136.388 | 4.253 | 4.135 | 3.858 |
| Pitch | 5.835 | 129.903 | 4.240 | 4.152 | 3.933 |
| Head | 5.875 | 126.732 | 4.232 | 4.174 | 4.500 |
| Back | 5.850 | 128.298 | 4.284 | 4.185 | 4.744 |
| Join | 5.862 | 128.298 | 4.174 | 4.147 | 4.716 |

All table values are pooled medians. Join lowers mean passage boundary
error by .085 dB relative to Pitch, with a descriptive passage bootstrap
interval of [−.130, −.041]. The paired word mel difference is −.005 dB
[−.017, +.010]. HNR has 2,031 common strongly harmonic reference points.
Every continuation reduces generated median HNR substantially and raises
the error, from 3.933 to 4.500–4.744 dB. The 64 earlier passages repeat
the harmonicity loss. Join lowers their mean passage word-mel error by
.017 dB [−.029, −.005] over Pitch. These results give a local research
candidate with a measured boundary-motion gain and a harmonicity cost.
The [periodicity follow-up](neural-decoder-periodicity.md) measures how much
of that cost can be recovered during waveform training.

Joins render on CPU. The explicit WAV command produced 4.82 s of valid
22.05 kHz mono audio. Four [modern prompts](../protocols/modern-acoustic-boundaries.json)
were separately rendered and level-matched pairs kept locally. Direct
listening remains open.

## Commands

```bash
. local/env.sh
r=local/acoustic-boundaries
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-acoustic-boundaries.json
pitch=local/cori-speech/catalog-92/sources/secret-agent-v2/word-balance/intervals/ordinary.pt
mkdir -p "$r/controls"
for i in 0 1 2; do python -m experiments.neural.retime_freeze "$r/controls/x$i.pt" "$i"; done
python -m experiments.neural.acoustic_boundaries prepare "$r/controls" "$r/cache.pt"
python -m experiments.neural.acoustic_boundaries fit "$r/cache.pt" "$r/fit"
python -m experiments.neural.acoustic_boundaries select "$r/fit" "$r/play" --pitch "$pitch"
models=(--model base local/cori-speech/neural/neural.pt --model pitch "$pitch")
for m in head back join; do models+=(--model "$m" "$r/play/$m/attention.pt"); done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 13 24
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/frozen" "$r/scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
python -m experiments.evaluation.acoustic_boundary_score "$r"
```

The earlier 64-passage check streams the same five readers with Vocos using
`experiments.neural.cadence_data.sample(False)` and
`experiments.neural.turn_playback.streamed`. Use
`experiments/evaluation/rhythm_metrics.py` and `experiments/evaluation/repeat_harmonics.py` on those renders.
