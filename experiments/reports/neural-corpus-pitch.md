# Pitch adaptation with the expanded corpus

Use the current neural reader and the [Secret Agent inventory](../../docs/corpus-expansion.md).
Four runs per seed compare the four original books with the addition
of Secret Agent sections 1–10. Match seeds, 450 optimizer steps,
4,096-frame batches and the learning rate schedule. The expanded arms
draw one additional-inventory batch every four steps. Both arms draw
the same original-inventory batches for steps that use those data.

Adapt the phrase and prosody heads of the two pitch predictors
through the reader's calibrated pitch path, for 1,408,518 trainable
parameters. Aligned sentences supply
phone times and measured F0 for the training loss. The text-inferred
word pitch residual is omitted on this aligned clock. Frame loss uses
voiced log-F0 MAE, with weights .7 for per-sentence distribution
matching and .16 for pitch intervals at four time scales. Test
whether adding .3 times the log-mel reconstruction loss through the
frozen acoustic decoder helps. Timing, the text models for word pitch
and pauses, the rest of the acoustic decoder, and Vocos are frozen.

Use the endpoint of each run. Record aligned metrics on the same
24 batches of the earlier development tracks at steps 0, 50, 150,
300 and 450. Each run spent 10.3–12.5 seconds in the timed GPU loop
and reached approximately 2,110 MiB peak allocation on the RTX 3060.
These metrics test the fitted pitch path on a reference
phone clock. Evaluate text-to-waveform pitch and spectra separately
on 64 earlier development passages and on
[eight predeclared passages](../protocols/secret-agent-pitch-development.json)
from Secret Agent chapter XI, part 1. Freeze all nine readings
per passage before downloading that reserved section. Use the
same text-only route on [four modern prompts](../protocols/modern-corpus-pitch.json).
For each evaluation extract word spectra and pitch from the actual
decoded audio.

## Chapter XI and earlier passages

All eight aligned references in chapter XI, part 1, passed lexical
validation. They contain 521 words and 3,062 common voiced points.
Text-derived controls and envelopes matched byte for byte across
the nine readings. The four-book development comparison contains
64 passages and 1,869 words.

| Fit | Aligned F0 MAE cents | Chapter XI median F0 cents | Chapter XI median mel dB | Four-book median F0 cents |
|---|---:|---:|---:|---:|
| Parent | 151.46 | 113.19 | 5.564 | 111.73 |
| Pitch, four books | 150.21 / 149.97 | 107.57 / 108.24 | 5.533 / 5.522 | 112.95 / 113.19 |
| Pitch, five books | 149.30 / 149.39 | 106.57 / 107.07 | 5.518 / 5.526 | 113.19 / 111.73 |
| Pitch + mel, four books | 150.14 / 149.92 | 107.57 / 108.24 | 5.527 / 5.526 | 112.95 / 113.19 |
| Pitch + mel, five books | 149.26 / 149.36 | 106.41 / 107.57 | 5.512 / 5.516 | 111.73 / 111.73 |

For five-book pitch + mel, the mean paired passage improvement on
chapter XI was 5.63 and 6.40 cents. The descriptive passage bootstrap
intervals for the changes were [−13.39, +1.96] and [−13.76, +1.39].
Each seed improved five of eight passages. On the four earlier books
the corresponding mean changes were +0.47 and +0.38 cents. The extra
mel loss changed the result by less than a cent on chapter XI
relative to the five-book pitch-only fit.

The per-passage median P90–P10 range on chapter XI fell from 573
cents to 511 in both five-book pitch + mel candidates. The real
reading measured 563 cents. On the four new prompts the median
range from Praat was 645 cents for the parent and 590 and 579 for
the two candidates. The modern prompts have no target reading.

## Inventory calibration and chapter XII

Use 120 fixed alignment batches drawn from training only, with every
fourth from the added inventory. Compare the P90–P10 predicted
pitch span of each fit and the parent on the same measured voiced
frames. Take the median ratio over the 1,395 sequences with sufficient
voicing and span. The resulting sentence gains are 1.09909 and 1.11167.
The gains scale the base prediction about its voiced mean before the
later word-level correction.

Evaluate the parent, the two uncalibrated five-book pitch + mel
fits and the two calibrated fits on eight
[predeclared passages](../protocols/secret-agent-range-development.json)
from chapter XII, part 1. Freeze all five text-only renders before
fetching section 13. This section is disjoint from the inventory
and the first pitch panel.

### Results

All eight references aligned, covering 654 words and 3,886 shared
voiced points. The four-book comparison reuses the same 64 passages.

| Fit | Chapter XII F0 cents | Chapter XII F0 span | Chapter XII mel dB | Four-book F0 cents |
|---|---:|---:|---:|---:|
| Recording | — | 575 | — | — |
| Parent | 108.92 | 577 | 5.488 | 111.73 |
| Five-book pitch + mel | 115.46 / 115.08 | 520 / 517 | 5.496 / 5.499 | 111.73 / 111.73 |
| With inventory range calibration | 118.08 / 120.83 | 562 / 562 | 5.490 / 5.501 | 115.46 / 115.46 |

The chapter XI pitch gain failed to replicate on chapter XII.
Range calibration restored most of the missing P90–P10 span.
The extra span increased F0 error on both test panels. On the four
modern prompts it raised the median range from 590 / 579 to 633 /
631 cents. The parent measured 645 cents.

As a placement check, extract Praat F0 with 85 Hz and 485 Hz limits,
take the 75th percentile across voiced frames per word, and keep
common words with at least three voiced frames in each reading.
On 501 such words from chapter XI, the median passage overlap of the
highest-pitched word quartile with the original was .612 for every
fit and the parent. On 631 words from chapter XII, overlap was
.633 for the parent and .633 / .656 after calibration. Corresponding
median rank correlations were .657 and .646 / .646. These checks
point to the placement and direction of pitch events as the next
modelling problem. Keep the existing default.

The short CPU stream produced 12.31 seconds of valid PCM in 4.87
seconds wall time with CUDA hidden. Level-matched reference and
modern comparisons are stored locally. Model-side listening was
unavailable.

## Reproduce

Use the [local lab and catalogue environment](../../docs/corpus-expansion.md).
The Secret Agent source and full inventory are the inputs from the
acoustic corpus trials.

```sh
. local/env.sh
base="$PWD/local/cori-speech/catalog-92/sources/secret-agent-v2"
root="$base/pitch-trials"
protocol="$PWD/experiments/protocols/secret-agent-pitch-development.json"
python -m experiments.neural.corpus_pitch_trials "$root" "$base/inventory"

models=(--model parent local/cori-speech/neural/neural.pt)
for fit in pitch-old pitch-full mel-old mel-full; do
  for seed in 591 592; do
    name="$fit-$seed"
    models+=(--model "$name" "$root/$name/neural.pt")
  done
done
python -m experiments.evaluation.willows_panel "$base/book.txt" "$root/frozen-confirm" \
  --edition secret-agent --protocol "$protocol" "${models[@]}"
python -m training.corpus.fetch_catalogue_book secret-agent "$base" --development 11

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$base" \
  "$root/frozen-confirm" "$root/scored-confirm" --edition secret-agent \
  --protocol "$protocol" --whisper-model "$asr/small-en"
```

For the four-book panel, freeze
`tools.cadence_data.sample(False)` with `tools.turn_playback.streamed`
for the same nine checkpoints. Set `state["vocoder"] = "vocos"` for
each before rendering. Then run `experiments/evaluation/rhythm_metrics.py` on the output
directories. Use the same streamer for the modern prompts after
checking their text against both inventories with
`tools.modern_readings.novel`.

To produce the scaled variants, run
`experiments/neural/corpus_pitch_range.py` with the new output directory
`$root/range-models`, the inventory path, and both
`mel-full` checkpoint paths. Freeze a panel from the parent,
the two supplied checkpoints, and the two new checkpoints under
`range-models`. Use `experiments/protocols/secret-agent-range-development.json`
for rendering and scoring, and fetch `--development 13` after freezing.
