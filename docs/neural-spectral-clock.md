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

The [new protocol](../protocol/scarlet-letter-spectral.json) declares 16
passages in sections 11 and 22 of *The Scarlet Letter*. Reserve all its
recordings from fitting. Fetch the two new reference recordings after
the waveform and text-only control manifests are frozen. Evaluate the
same models on the 109 later four-book development excerpts. Use
[fresh modern prompts](../protocol/modern-spectral-clock.json) for
standalone rendering without a distance score.

## Reproduction

```sh
. local/env.sh
r=local/spectral-clock
mkdir -p "$r"
for j in 0 1 2; do python tools/retime_freeze.py "$r/x$j.pt" "$j"; done
python tools/spectral_clock.py prepare "$r"
python tools/spectral_clock.py fit "$r"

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
panel=protocol/scarlet-letter-spectral.json
python tools/willows_panel.py "$b/scarlet-letter-v2/book.txt" "$r/frozen" \
  --edition scarlet-letter --protocol "$panel" "${models[@]}"
python tools/fetch_catalogue_book.py scarlet-letter "$b/scarlet-letter-v2" --development 11 22

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python tools/willows_score.py "$b/scarlet-letter-v2" "$r/frozen" \
  "$r/scored" --edition scarlet-letter --protocol "$panel" --accents --whisper-model "$asr/small-en"
```

For the four-book check, stream the nine checkpoints with Vocos using
`tools.cadence_data.sample(False, True)` and `tools.turn_playback.streamed`.
Score them with `tools/rhythm_metrics.py` and `--remainder`.
