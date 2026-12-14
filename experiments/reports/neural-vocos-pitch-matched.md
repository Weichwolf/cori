# Pitch-matched acoustic targets for Cori + Vocos

The [Vocos inversion study](neural-vocos-inverted-mel.md) decoded
substantially closer spectra when supplied with information from the
recording. The [VITS pitch trial](neural-vits-waveform-pitch.md) moved
pitch errors slightly and worsened spectral error. This experiment
changes the Cori + Vocos acoustic target instead. It asks whether the
model learns better spectra when the harmonics in the training target
sit near the pitch its text predictor actually produces.

## Preparing the acoustic targets

Use the hash-ranked inventory passages of `retime_freeze.panel` and
keep complete passages of 70–1,000 native Mel frames. The fitting and
internal sets use separate chapters. Take the original samples from
the audited four-book inventory. Render the anchor .35 seed 853 reader
from each complete text and match frame times inside phones in
words whose full phoneme sequences agree with the alignment. Keep
its text-derived pronunciation, pitch, timing and gain models frozen
for the rest of the experiment.

Within each matched voiced phone, use the decoded text reader's Praat
F0 as the requested pitch of the recorded training signal. Apply a
smoothed correction of at most ±300 cents on strongly voiced source
frames with both tracks in range. Discard requests smaller than
30 cents. Resynthesize twice with Praat overlap-add, once with the
unaltered pitch tier and once with the altered tier. Add only their
log-Mel difference, limited to ±1.5, to the unmodified recording's
analysis. Use frames whose resynthesized pitch comes within 90 cents
of the requested change. This subtraction reduces the influence of
resynthesis on the target. Silent phones, unvoiced frames and failed
pitch shifts retain the original spectral target.

Compare two acoustic fits with matched passage draws and seeds 961
and 962. Each updates the prosody conditioning projection, five
acoustic decoder blocks and the Mel head. Both use the previous
upper-band-weighted interpolation between the frozen prediction and
the inventory target. Both penalize squared drift from the frozen
text reader's Mel, and every fourth update adds decoded Mel loss and
harmonicity drift measured against the frozen decoder. These waveform
losses use the original reference target and the same Vocos weights
in both arms. Use four passages per update, AdamW at .00005 and select
among 75, 250 and 500 updates against the common unshifted internal
criterion.

## Reconstruction and internal fit

Preparation takes 132 seconds and retains 395 fitting passages and 99
internal passages. The exact pronunciation guard maps 188,073 and
47,883 frames, about 75% and 74% of the two text clocks. Among shifted
frames with measurable resynthesized F0, 80,817 of 81,034 fitting
points and 20,602 of 20,670 internal points pass the 90-cent tolerance.
At accepted internal points, the median difference from the text
reader drops from 139.6 cents on the original to 10.8 cents after
resynthesis.

| Input decoded by the same Vocos weights | Mean level-adjusted log-Mel error on the 99 internal passages |
| --- | ---: |
| Text-only prediction on the reader's clock | .756 |
| Acoustic prediction with aligned phones, recorded F0 and energy | .491 |
| Measured Mel of the inventory recording | .198 |

The comparison maps the same matched phones from each passage. The
second row uses recorded timing and controls as an offline diagnostic.
The results identify headroom in both the timing/prosody inputs and
the acoustic prediction. Error differences are descriptive rather
than additive component estimates.

| Arm | Selected updates 961 / 962 | Internal unshifted Mel cost | Internal shifted Mel cost | Decoded Mel cost | Harmonic drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | .33201 | .32329 | .77952 | .00717 |
| Recorded | 500 / 75 | .32839 / .33007 | .32186 / .32243 | .77294 / .77642 | .08863 / .07127 |
| Pitch-matched | 250 / 75 | .32977 / .33056 | .32092 / .32177 | .77651 / .77703 | .07297 / .07514 |

The selection check uses 25 evenly spaced internal passages. All
four runs fit 1,138,640 parameters in 14–16 seconds per arm and seed
on the RTX 3060 at a peak allocation of 497 MiB. Auditing the four
checkpoints finds changes in exactly 36 acoustic tensors.

## Held comparison

Reserve [nine Scarlet Letter paragraphs](../protocols/scarlet-letter-vocos-pitch-matched.json)
from archive sections 10, 18 and 22. In each section choose the three
lowest SHA-256 ranks under `vocos-pitch-matched-v1:{section}:{index}`
among paragraphs of 48–140 words. Exclude normalized word sequences
that occur in any earlier Scarlet Letter protocol, including split
archive tracks. Replicate on the ten previously reserved
[Seacole paragraphs](../protocols/seacole-inverted-mel.json). Freeze
all text-derived controls, gain arrays and WAVs before scoring either
panel. Check that only waveforms and the designated acoustic layers
change between the fits and their starting reader.

Eight Scarlet Letter paragraphs pass for 850 aligned words.
The locator misses the text endpoint in 610-019. All ten Seacole
paragraphs pass for 1,356 words. The models' controls and gain
envelopes hash identically across all 19 renders, the sample counts
match, and no reading reaches the PCM limiter.

| Reader | Scarlet Mel median (dB) | Seacole Mel median (dB) | Scarlet F0 median (cents) | Seacole F0 median (cents) |
| --- | ---: | ---: | ---: | ---: |
| Parent | 5.610 | 5.337 | 107.56 | 96.20 |
| Recorded 961 | 5.693 | 5.390 | 106.57 | 96.20 |
| Recorded 962 | 5.642 | 5.349 | 108.24 | 96.74 |
| Pitch-matched 961 | 5.667 | 5.372 | 108.24 | 96.74 |
| Pitch-matched 962 | 5.625 | 5.358 | 107.56 | 96.74 |

| Pitch-matched change | Scarlet mean Mel (dB) | Seacole mean Mel (dB) |
| --- | ---: | ---: |
| Against the recorded-target fit | −.0136 [−.0174, −.0103] | −.0117 [−.0181, −.0057] |
| Against the parent | +.0443 [+.0366, +.0543] | +.0153 [+.0088, +.0211] |

Weight passages equally after averaging the two seeds and use 10,000
paired bootstrap draws with seed 961962. The small improvement against
the recorded-target fit is mainly in word-average spectral shape
(−.0289 and −.0212 dB). The within-word trajectory changes by
+.0016 and −.0010 dB. The intervals for both trajectory changes
include zero. Pitch comparisons use 5,287 and 8,684 common voiced
points. Median word duration error remains 22.24 and 20.84 ms.
The paired change in mean HNR error against the parent is −.009 and
+.001 dB, with both intervals spanning zero. The HNR comparison has
2,002 and 3,246 common strong reference points.

Matching the targets reduces the spectral cost of acoustic fine-tuning
on both books. The starting reader still has the best Mel result.
The remaining acoustic prediction and control gaps in the reconstruction
probe are much larger than the change from matching the training F0.

## CPU playback

The pitch-matched seed 961 checkpoint renders a new prompt about a
kettle and a switched-off socket in the ordinary Cori CLI using Vocos
on CPU. It produces 6.107 seconds of speech. The first PCM arrives
after 3.773 seconds while stdin is still open. The full stream is
byte-identical to the separate WAV invocation.

The session audio interface omitted the new-text audition and the held
comparison. The results are based on signal measurements and playback
checks.

## Reproduction

Use the [Vocos assets](neural-vocoder-alternatives.md) and the
[band-anchor parent](neural-vocos-band-anchor.md). Prepare a new
output directory. The internal aligned diagnostic follows
`vocos_harmonics.aligned_mel` on the same 99 inventory passages, with
the pitch-matched study's frame pairing for the measured cost.

```bash
. local/env.sh
r=local/vocos-pitch-matched
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
mkdir -p "$r"
python -m experiments.neural.vocos_pitch_matched "$parent" prepare "$r/cache.pt"
python -m experiments.neural.vocos_pitch_matched "$parent" fit "$r/cache.pt" "$r/fit"
models=(--model parent "$parent")
for arm in recorded pitch-matched; do
    for seed in 961 962; do
        name=$arm-$seed
        models+=(--model "$name" "$r/fit/$name.pt")
    done
done
scarlet=experiments/protocols/scarlet-letter-vocos-pitch-matched.json
seacole=experiments/protocols/seacole-inverted-mel.json
python -m experiments.evaluation.willows_panel "$s/scarlet-letter-v2/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$scarlet" "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/seacole/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol "$seacole" "${models[@]}"
```

Verify both render manifests before running `willows_score` on the
two panels with `--harmonics --mel-breakdown`. Use the pinned
`small-en` locator and local `whisper-align/deps` for Scarlet Letter.
For Seacole use `--aligned-reference local/vocos-inverted-mel/seacole-scored`.
