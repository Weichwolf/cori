# Longer training for text-derived Vocos features

## Design

Keep the Vocos Anchor checkpoint and waveform decoder fixed. Add a
384-channel acoustic network (10,775,891 trainable parameters) with
five residual convolution blocks predicting corrections to log pitch,
voicing logits and energy. The existing acoustic decoder receives those
updated controls. Seven more residual blocks take that spectrum and
the new text features to correct the 80 log Mel bands. Both output
projections start at zero. Explicit corrections are bounded by 0.6
in the model's log-pitch scale, 2 in voicing logit, 0.6 in energy
and 1.5 in each Mel channel. Phone timing stays fixed.

Give every eligible sentence or punctuation-bounded unit one visit per
epoch, shuffled in length buckets. Aligned phones and durations are
available in training. All pitch, voicing, energy and spectral inputs
to the new network come from model predictions. Measured trajectories
only supply loss targets. The aligned inventory omits the extra text
prominence input, which remains enabled for free speech.

The four-book dash-joins inventory supplies 9,626 units plus 311
validation units from tracks 5, 110, 211 and 326. The Secret Agent,
Seacole and Moving Picture Girls add 3,722, 1,436 and 2,825 training
units. Total fitting time is 23.744 hours per epoch, with 0.468 hours
for internal validation. This validation monitors the continuation.
The historical parent has its own training history. The independent
text-only evaluation uses reserved development chapters.

Seed 1701, 6,144 padded frames per batch, BF16 convolutions, AdamW with
gradient norm clipping at 1, 500 updates of warmup and cosine decay
from 0.00018 to 0.000018 over 80 epochs. Track a weighted sum of
per-unit errors on all 311 validation units. The terms are Mel L1,
adjacent difference L1, mismatch in per-band mean absolute movement,
mismatch in mean absolute spectral curvature, voiced log-pitch L1,
voicing binary cross entropy and energy L1. Weights are 1, .20, .32,
.12, .32, .14 and .18. Movement, curvature and adjacent differences
use active frames only. Track the lowest validation score including
the untrained start, alongside fixed epoch snapshots. This criterion
can reward added roughness, so confirm by listening.

## Reproduction

Use the [Anchor assets](../../docs/readers.md), prepared dash-joins and
catalogue inventory directories. Compute Moving Picture Girls spectra
once if absent. All acoustic data stays under local/.

```bash
. local/env.sh
i=local/cori-speech/catalog-92/sources/moving-pictures/inventory
test -d "$i/mel22" || python -m training.corpus.reading_data "$i" "$i/clause-units.json" "$i/mel22"
r=local/acoustic-detail
python -m experiments.neural.vocos_long "$r" --prepare
python -u -m experiments.neural.vocos_long "$r" | tee "$r/train.log"
```

Use --resume with the same arguments after an interruption to restore
the last completed epoch, optimizer and CUDA random state. Keep each
new trial in a separate directory.

## Saved controls

```bash
r=local/acoustic-detail
CUDA_VISIBLE_DEVICES='' python -m inference.vocos_controls export "$r/joint384/epoch-1.pt" \
    '“Keep walking,” her mother whispered. “Do not turn around. We are nearly home.”' "$r/test.pt"
python -m inference.vocos_controls render "$r/test.pt" "$r/test.wav"
```

The CPU export holds predicted Hz, voicing probability, model energy
and log Mel per 256 samples at 22,050 Hz, plus breath spectra, seed,
mix envelope, gain and pause edits. It includes the adapted Vocos
projection and air network weights. Replay uses the local base Vocos
weights without loading the reader, lexicon, text or any recorded PCM.
The Mel already encodes the three explicit controls, so changing Hz
alone in this file will not repitch the waveform. A separate renderer
can use the explicit controls. The test above spans three windows and
a shortened pause and reproduces identical PCM in a separate process.
