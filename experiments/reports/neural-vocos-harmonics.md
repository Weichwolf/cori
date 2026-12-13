# Vocos waveform projection fitted to Cori

The [previous spectral experiment](neural-spectral-clock.md) changed the
text model's mel output. The bounded corrections increased errors in
measured harmonicity on the four-book panel. Here the waveform decoder
learns from Cori while the text model and mel predictions stay fixed.

## Fit

Take the hash-ordered inventory and chapter split from the predicted
phone clock study. Keep complete passages with 90–650 vocoder frames.
This leaves 191 fitting passages (1,022.53 s) and 52 inner passages
(280.90 s), disjoint from the development and locked sections. Extract
22.05 kHz audio from the verified 44.1 kHz inventory, with the source
clip's offset and passage times. Interpolate recorded log mels onto
Vocos's half-hop frame centers, following the runtime. On every third
update smooth the input with a three-frame average. This tests modest
input smoothing while maintaining timing, and is not a simulation of all
the errors made by the text model.

Freeze the Vocos backbone. Cache its features for both inputs. Fit the
526,338 coefficients of its final projection jointly for magnitude and
phase through overlap-add and spectral reanalysis. Run 300 AdamW updates
with three passages per step, learning rate 0.00005, and gradient norm
cap one. Use matched draws for seeds 853 and 854 and leave four frames
at each edge out of the losses. Both arms use gain-adjusted log mel
and log magnitude up to 7.5 kHz, plus an absolute level penalty. Harmonic
adds a .35-weighted absolute error in log harmonic-to-residual power
around the reference fundamental and its multiples in four bands. Use
Praat voicing and HNR of at least 10 dB to select reliable supervision.
Weight by relative reference power per band. Pitch and harmonicity labels
are only needed for fitting and evaluation. At inference Vocos receives
the same mel sequence as the base reader.

The common inner criterion combines the four losses with weights
1, .35, .20 and .15. All four runs selected step 300. GPU fitting
took 1.96–2.13 seconds per arm on the RTX 3060 with up to 892 MiB
allocated, excluding feature extraction. The losses below are in
natural-log units. Balance error measures proximity to a spectral
mask around the measured fundamental.

| Input or fit | Log mel MAE | Log magnitude MAE | Harmonic balance MAE | Mean absolute level offset |
| --- | ---: | ---: | ---: | ---: |
| Base | .20491 | .45880 | .15493 | .06773 |
| Spectral 853 | .19726 | .44550 | .15417 | .00531 |
| Spectral 854 | .19734 | .44639 | .15402 | .00832 |
| Harmonic 853 | .19805 | .44584 | .15078 | .00529 |
| Harmonic 854 | .19808 | .44568 | .15099 | .00491 |

On the same 52 inner reconstruction passages, re-extract Praat HNR on
common points with at least 10 dB in the original and measurable pitch.
Of 10,984 reference points, 10,841 have HNR in all five waveforms. The
median absolute error is 1.534 dB for base Vocos, 1.438/1.440 dB for
Spectral, and 1.444/1.450 dB for Harmonic. Median F0 error on 10,971
common voiced points is 6.62 cents for base and 6.41–6.45 for the fitted
decoders. The added loss improves its spectral proxy. On measured HNR
the two losses yield similar reconstruction results. These are aligned
mel reconstruction results on passages used for checkpoint selection.

## Text-only readings

The [reserved protocol](../protocols/scarlet-letter-harmonics.json)
declares 16 new paragraphs from archive sections 9 and 21 of *The Scarlet
Letter*. None shares a sequence of twelve words with the four-book or
Secret Agent inventory. Verify identical text-derived phone controls and
level envelopes across all five readers. Freeze 80 WAVs and their controls
with hashes before downloading the two recordings. The four-book check
uses the same five readers on the 109 later development passages.

Fourteen paragraphs could be aligned in the new sections, covering
1,121 words and 7,073 shared pitch points. Word spectra and pitch come
from the rendered waveforms. Measure HNR at five phase points per word
on each recording's own clock. Of 2,866 strongly harmonic reference
points, 2,646 have finite HNR across all five syntheses.

| Reader | Word mel dB | F0 error cents | Relative word level error dB | Absolute HNR error dB |
| --- | ---: | ---: | ---: | ---: |
| Base Vocos | 5.675 | 122.834 | 1.955 | 3.834 |
| Spectral 853 | 5.681 | 122.256 | 1.926 | 3.876 |
| Spectral 854 | 5.683 | 122.834 | 1.907 | 3.866 |
| Harmonic 853 | 5.685 | 122.256 | 1.922 | 3.855 |
| Harmonic 854 | 5.682 | 122.256 | 1.919 | 3.861 |

All values are pooled medians. Median word duration error is 27.12 ms
in all readers. Every fitted projection increased mean word mel distance
in all 14 paragraphs. Mean paired increases are .019–.021 dB. The
descriptive passage bootstrap interval for Harmonic 854 is
[+.016, +.024] dB. Median HNR is 19.657 dB in the recordings,
17.967 dB for base Vocos and 17.717–17.760 dB for the fitted readers.
Relative word level error falls. Spectral and HNR errors rise in
text-only readings despite falling in reconstruction.

The earlier panel contains 2,905 words and 18,723 shared pitch points.
Median word mel error is 5.336 dB for base and 5.334–5.338 for the
adaptations. Mean paired passage errors increase by .004–.007 dB.
Median F0 and word duration errors are 119.443 cents and 22.20 ms in all
readers. Median relative level error improves from 1.746 dB for base
Vocos to 1.704–1.715 dB. On 7,083 common strongly harmonic points,
median absolute HNR error is 3.540 dB for base, 3.540/3.537 dB for
Spectral and 3.529/3.516 dB for Harmonic. The small harmonicity gain
on this older panel fails to replicate on the new chapters. Keep the
adapted projection as a research comparison.

The [reader-conditioned follow-up](neural-vocos-reader-conditioning.md)
uses predicted acoustic features in the vocoder fit and finds a
consistent text-only harmonicity gain with a small spectral cost.

Render four [new prompts](../protocols/modern-vocos-harmonics.json)
through each reader. For reference-first level-matched comparisons use
621-008 and 609-009, the smallest and largest spectral regressions for
Harmonic 854. The local output also contains blinded comparisons of the
new prompts. Audio sent to this session was omitted by the tool, so there
is no listening judgment. The candidate rendered 6.44 s of standalone
22.05 kHz mono on the CPU. A second CPU test emitted valid PCM 4.05 s
after process start with stdin still open, yielding 3.97 s of audio.

## Reproduction

Use the [local lab environment](../../docs/control-lab.md) and the pinned
[Vocos release](neural-vocoder-alternatives.md). The source experiment
uses the two given seeds, the local Inverted checkpoint and raw files
from the four-book corpus. Use fresh output directories.

```sh
. local/env.sh
r=local/vocos-harmonics
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-harmonics.json
mkdir -p "$r"
python -m experiments.neural.vocos_harmonics "$r/fit"
models=(--model base local/cori-speech/neural/neural.pt)
for arm in spectral harmonic; do
  for seed in 853 854; do
    m="$arm-$seed"
    models+=(--model "$m" "$r/fit/$m/attention.pt")
  done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" \
  --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 9 21
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/frozen" \
  "$r/scored" --edition scarlet-letter --protocol "$p" \
  --harmonics --whisper-model "$asr/small-en"
```

```bash
python - "$r/development" "${models[@]}" <<'PY'
from itertools import batched
from pathlib import Path
import sys
import torch
from tools.cadence_data import sample
from tools.turn_playback import streamed

torch.set_num_threads(1)
root = Path(sys.argv[1])
root.mkdir()
data = sample(False, True)
with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
    for _, name, checkpoint in batched(sys.argv[2:], 3, strict=True):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state["vocoder"] = "vocos"
        streamed(state, data, root/name)
PY
python -m experiments.evaluation.rhythm_metrics "$r/development" base spectral-853 spectral-854 \
  harmonic-853 harmonic-854 --remainder
python -m experiments.evaluation.repeat_harmonics "$r/development" --remainder
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python cori.py attention \
  --models "$r/fit/harmonic-854" 'The backup is ready.' -o "$r/cpu.wav"
```
