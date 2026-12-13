# Spectral corrections on the predicted phone clock

The [word pitch tests](neural-book-balance.md) reduced pitch error on
unseen passages. The median word mel distance in that test stayed
above 5.6 dB. Test a bounded acoustic residual for spectral shape
using recordings on the same text-predicted phone clock.

## Fit

Use the hash-order passage selection from the [text-clock study](neural-retime.md).
Freeze 512 fitting and 128 inner passages before reading acoustic
targets. Match the complete pronunciation of each word and retrieve
mel frames only for matched phones. A nominal target is selected
by fractional phone position. Local alternatives are two recorded
frames on either side, clipped to the same phone. Mask unaligned
frames, silence and target frames whose peak log mel is below −5.5.
The target recordings supply no timings, pitch or spectra in playback.

All fits use the same 96-wide residual, capped at 0.7 log units per
band, 240 optimizer steps and four passages per update. The base
reader is frozen. Use seeds 841 and 842, and select checkpoints on a
fixed loss combining exact spectral, smoothed spectral and
departure-from-parent errors on the inner passages.

- Point matches individual mel frames and their changes at the nominal
  alignment.
- Shape compares level-normalized spectral envelopes to the five possible
  within-phone frames. The soft weights prefer similar spectra and
  penalize large phase displacements. Keep nominal frame and energy
  losses and compare level-normalized averages within each matched word.
- Wave adds the same shape loss through frozen Vocos and log mel
  reanalysis for one whole passage every fourth update. The other
  passages and the nominal alignment remain the same.

## Evaluation

Render both seeds of each arm and the parent with Vocos. Also render
the previous Intervals pitch checkpoint and its combination with Shape
841. The latter two readings test the effect of the spectral correction
on a different pitch contour.

The [new protocol](../protocols/scarlet-letter-spectral.json) declares 16
passages in sections 11 and 22 of *The Scarlet Letter*. Reserve all its
recordings from fitting. Fetch the two new reference recordings after
the waveform and text-only control manifests are frozen. Evaluate the
same models on the 109 later four-book development excerpts. Use
[fresh modern prompts](../protocols/modern-spectral-clock.json) for
standalone rendering without a distance score.

## Results

The fitting mask retained 279,814 frames across 512 passages and the
inner mask retained 71,012 across 128 passages. Fitting took 1.5–2.9 s
per arm and seed on the RTX 3060, with peak allocations of 1.08–1.24 GiB.
Times exclude cache preparation. The parent inner errors were 0.7460
on the nominal frames and 0.3287 on the level-normalized envelopes.
Both diagnostics improved at the selected checkpoints.

| Arm | Seed 841 selected step | Nominal error | Envelope error | Seed 842 selected step | Nominal error | Envelope error |
|---|---:|---:|---:|---:|---:|---:|
| Point | 240 | .7304 | .3262 | 80 | .7329 | .3268 |
| Shape | 240 | .7352 | .3259 | 240 | .7376 | .3263 |
| Wave | 240 | .7372 | .3264 | 240 | .7383 | .3265 |

Thirteen new paragraphs passed scoring, with 880 words and 5,279 common
voiced samples. Two text anchors had low coverage and one endpoint could
not be found. Both sections were downloaded after the frozen render
manifest was written.

| Reader | Scarlet median mel, dB | Scarlet median F0, cents | Scarlet median word level error, dB | Four-book median mel, dB | Four-book median F0, cents |
|---|---:|---:|---:|---:|---:|
| Parent | 5.783 | 128.30 | 1.907 | 5.336 | 119.44 |
| Point 841 | 5.811 | 126.73 | 1.880 | 5.355 | 118.08 |
| Shape 841 | 5.786 | 126.73 | 1.850 | 5.319 | 119.44 |
| Wave 841 | 5.789 | 128.30 | 1.868 | 5.319 | 119.44 |
| Point 842 | 5.799 | 124.60 | 1.894 | 5.355 | 118.08 |
| Shape 842 | 5.773 | 126.73 | 1.863 | 5.324 | 119.44 |
| Wave 842 | 5.781 | 126.95 | 1.889 | 5.327 | 119.44 |
| Intervals pitch | 5.790 | 116.76 | 1.938 | 5.339 | 116.23 |
| Combined | 5.789 | 116.76 | 1.851 | 5.318 | 116.23 |

Point increased the mean passage distance by 0.040 and 0.042 dB
over the parent. Shape changes were −0.002 and −0.003 dB.
Wave changes were +0.010 and −0.003 dB. The descriptive paired
passage bootstrap intervals for Shape and Wave span zero in both
seeds. The combined reader has the same median pitch error as
Intervals and lower relative level error.

On the 109 earlier passages and 2,905 words, Shape reduced mean
passage mel distance by 0.032 and 0.021 dB across the two seeds.
Wave reduced it by 0.022 and 0.023 dB. Relative to Intervals pitch
alone, Combined reduced the earlier-panel mean by 0.031 dB
[−0.036, −0.025]. On the new panel that change was 0.007 dB in the
same direction [−0.017, +0.003]. These passage intervals are descriptive
and use comparisons within recordings. The acoustic controls were
identical within each fixed-pitch group, and median duration error
remained 24.44 ms on Scarlet and 22.20 ms on the earlier panel.
The tests leave a spectral gap of more than 0.7 dB to the 5 dB goal
on this independent sample. Retain Combined as a listening candidate.

On 6,996 common earlier-panel word phase samples with strong original
harmonics, median absolute harmonicity error was 3.519 dB for Parent,
3.549 for Intervals and 3.774 for Combined. All acoustic arms increased
this error. The small spectral gains do not establish a timbre or
naturalness advantage.

The largest Shape 842 spectral improvement and regression are 611-007
and 622-008. Local files contain level-matched original-first trios
with anonymous renderer order. This session could verify the WAV files
and did not have access to their audible contents. The standalone CPU
Wave 841 command produced 7.60 s of 22,050 Hz mono audio on a new prompt.
The Combined CLI produced the first CPU PCM after 4.03 s while stdin
was still open. That two-sentence stream contained 5.76 s of audio.

## Reproduction

```sh
. local/env.sh
r=local/spectral-clock
mkdir -p "$r"
for j in 0 1 2; do python -m experiments.neural.retime_freeze "$r/x$j.pt" "$j"; done
python -m experiments.neural.spectral_clock prepare "$r"
python -m experiments.neural.spectral_clock fit "$r"

b=local/cori-speech/catalog-92/sources
pitch="$b/secret-agent-v2/word-balance/intervals/ordinary.pt"
python - "$r" "$pitch" <<'PY'
from pathlib import Path
import sys
import torch
r, pitch = map(Path, sys.argv[1:])
state = torch.load(r/"fit/841/shape/attention.pt", weights_only=True, map_location="cpu")
word = torch.load(pitch, weights_only=True, map_location="cpu")["word_accents"]
torch.save(dict(state, word_accents=word), r/"combined.pt")
PY
models=(--model parent local/cori-speech/neural/neural.pt)
for seed in 841 842; do
  for arm in point shape wave; do
    models+=(--model "$arm-$seed" "$r/fit/$seed/$arm/attention.pt")
  done
done
models+=(--model pitch "$pitch" --model combined "$r/combined.pt")
panel=experiments/protocols/scarlet-letter-spectral.json
python -m experiments.evaluation.willows_panel "$b/scarlet-letter-v2/book.txt" "$r/frozen" \
  --edition scarlet-letter --protocol "$panel" "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b/scarlet-letter-v2" --development 11 22

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b/scarlet-letter-v2" "$r/frozen" \
  "$r/scored" --edition scarlet-letter --protocol "$panel" --accents --whisper-model "$asr/small-en"
```

For the four-book check, stream the nine checkpoints with Vocos using
`tools.cadence_data.sample(False, True)` and `tools.turn_playback.streamed`.
Score them with `experiments/evaluation/rhythm_metrics.py` and `--remainder`.
