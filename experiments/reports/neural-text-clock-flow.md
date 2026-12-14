# Residual flow matching on the text-derived phone clock

The [earlier pitch-conditioned flow](neural-pitch-flow.md) preserved the
requested F0 more closely after adding pitch features. The longer run
changed the spectral distribution with little effect on word-level error
or paired listening. It was fitted on aligned phone times. This study
matches the architecture of a one-pass residual predictor and a flow
predictor, lets both see predicted phone times during fitting, and trains
through the same frozen vocoder at regular intervals.

The flow uses a linear interpolation from Gaussian noise to the residual
log-Mel target. The model predicts the interpolation velocity. The model
starts from the existing Mel prediction, which fixes the phone order,
duration and base pitch. Conditional flow matching can also serve as the
complete acoustic model. [Matcha-TTS](https://arxiv.org/abs/2309.03199)

## Data and comparison

Use the .35 seed 853 [Vocos band-anchor reader](neural-vocos-band-anchor.md).
Reuse the [frozen text-clock cache](neural-vocos-pitch-matched.md) made
from the exact checkpoint. In the cache, frame pairs only match within
phones in words whose pronunciation agrees with the inventory alignment.
Map the recorded spectra to the generated phone clock and shift accepted
voiced frames toward the reader's F0 for the decoder target. Keep the
unshifted mapped spectra for waveform loss and internal comparison.

Alternate minibatches from the aligned and text-derived clocks. The
aligned arm reads intact sentence or punctuation units from the audited
four-book fitting split and predicts F0 from text on the aligned clock.
It extends the same chapter split used to create the text-clock cache.
Exclude the complete aligned and text-clock check chapters from fitting.
The text-clock batches draw from the 395 matching inventory passages.
Use 25 evenly indexed passages from the 99 separate internal passages
for model and checkpoint comparison on the predicted clock.

Reuse the six-layer temporal flow, width 160, including predicted pitch
and voicing features, and project the frozen acoustic decoder's final
hidden state to 64 channels. The direct arm has the same parameters
and predicts the entire correction with zero initial noise in one pass.
Both arms minimize squared error in the predicted residual or velocity.
The loss favors higher Mel bands. All playback retains the first 21
Mel bands and all silent frames. Ramp the correction from zero at band
20 to full at band 40. Limit the pre-taper residual to ±3 log units.

Every eighth update differentiates through Vocos using one complete
text-clock passage. Add .25 times waveform-derived log-Mel error and
.15 times deviation from the parent's decoded harmonic balance. On
those updates the flow receives the extrapolated endpoint of its
current velocity estimate. Most text-clock updates use five whole
passages, and aligned updates use nominal 3,072-frame batches.

Fit with matched draws for seeds 1001 and 1002, AdamW at .00045 with
cosine decay to .00008 and 2,400 updates. Select at updates 250, 850 and
2,400 using the centre-mode internal objective. It adds log-Mel MAE,
.10 times spectral movement error, .35 times decoded Mel MAE and .15
times harmonic balance drift. At playback, use six Euler steps for the
flow. Compare a zero initial residual with a fixed seeded Gaussian at
temperature .35. Keep the same selected weights in both cases.

## Internal text-clock selection

The aligned input supplies 6,292 fitting units under the frozen chapter
split. Each fit updates 1,178,256 parameters, takes 55–63 seconds on
the RTX 3060 and uses up to 1,729 MiB peak allocated. All four fits select
update 2,400. The following values average errors over the same 25
internal text-only readings. Magnitude and waveform errors are in
natural-log Mel units. Motion compares the average absolute Mel change
at 1, 4 and 12 frames. Drift compares voiced harmonic balance with the
parent output on the same pitch contour.

| Mode | Mel MAE | Mel motion error | Decoded Mel MAE | Harmonic drift |
| --- | ---: | ---: | ---: | ---: |
| Parent | .73976 | .18496 | .77952 | 0 |
| Direct 1001 / 1002 | .73647 / .73632 | .19959 / .19798 | .77530 / .77509 | .06575 / .06971 |
| Flow, zero start 1001 / 1002 | .75011 / .75269 | .20762 / .20253 | .78949 / .79159 | .17624 / .14675 |
| Flow, temperature .35 1001 / 1002 | .75272 / .75401 | .20130 / .19609 | .79165 / .79284 | .16418 / .15588 |

The direct arm lowers decoded Mel error by about .004 and increases
motion error. Both flow playback modes increase decoded Mel error.
Screen 6, 12 and 24 integration steps at temperatures 0, .35, .7 and 1
on the same internal passages. At the training temperature of 1, six
steps lower motion error to .14559/.14336 and raise decoded Mel error
to .83809/.83764. Increasing integration at any fixed temperature
increases decoded Mel error for both seeds. The six-step zero start
gives the lowest decoded Mel error in the grid. It still exceeds the
parent by about .010–.012.

## Held narration

Reserve nine [Secret Agent passages](../protocols/secret-agent-text-clock-flow.json)
from sections 11, 13 and 14. Take the three lowest hashes of
`text-clock-flow-v1:{section}:{index}` among previously unused paragraphs
of 52–135 normalized words per section. Replicate on the ten
[Seacole passages](../protocols/seacole-inverted-mel.json). Freeze the
parent and six candidate outputs on both books before scoring. The
phoneme frames and gain arrays hash identically. The model audit also
checks exact matches of acoustic and vocoder weights in every candidate
and of flow weights between temperatures for each seed.

All 19 passages pass alignment, with 812 comparable words in Secret
Agent and 1,356 in Seacole. The outputs retain equal sample counts per
passage and stay below the PCM limiter. F0 medians use 5,137 and 8,646
common voiced samples respectively.

| Mode | Secret Agent median Mel (dB) | Seacole median Mel (dB) | Secret Agent F0 (cents) | Seacole F0 (cents) |
| --- | ---: | ---: | ---: | ---: |
| Parent | 5.793 | 5.337 | 157.49 | 96.20 |
| Direct 1001 / 1002 | 5.836 / 5.833 | 5.384 / 5.384 | 155.14 / 156.48 | 96.20 / 96.20 |
| Flow, zero start 1001 / 1002 | 5.855 / 5.840 | 5.490 / 5.463 | 157.49 / 155.72 | 97.56 / 94.63 |
| Flow, temperature .35 1001 / 1002 | 5.894 / 5.907 | 5.487 / 5.481 | 156.48 / 155.72 | 96.74 / 95.67 |

| Mode | Secret Agent mean Mel change (dB) | Seacole mean Mel change (dB) |
| --- | ---: | ---: |
| Direct | +.0617 [+.0500, +.0736] | +.0357 [+.0291, +.0425] |
| Flow, zero start | +.0824 [+.0645, +.1028] | +.1221 [+.1043, +.1385] |
| Flow, temperature .35 | +.1127 [+.0982, +.1255] | +.1294 [+.1109, +.1465] |

The direct fit's word-average spectral shape error rises by .112 and
.079 dB. Its within-word trajectory error changes by +.004 and −.001
dB. In the flow with zero start, the trajectory penalty reaches .062
and .078 dB. Sampling at .35 adds another .026 and .015 dB to that
trajectory error. Mean F0 and HNR changes against the parent remain
small, with intervals spanning zero on both books. Word-duration
medians remain 23.51 and 20.84 ms. Level-matched impulse detector
counts range from 22–29 and 38–60 across readers, including 28 and 51
for the parent.

The direct predictor's small internal spectral gain reverses on both
books. The flow has the larger held penalty. Retain the default
reader. Keep the locally level-matched auditions of `511-081`, `514-031`,
`717-003` and `715-009`, the passage extrema in sampled versus direct
Mel error on the two panels.

## CPU playback

The direct and sampled variants from seed 1001 read two new sentences
about a missing parcel in the offline CLI. Each produces 6.896 seconds
of audio. First PCM arrives after 3.79 and 3.83 seconds respectively
while stdin remains open. The fragmented stream matches the separate
WAV invocation byte for byte. Audio tool output was unavailable for
direct listening. The existing pitched and unpitched flows reproduce
the exact Mel tensors from their preceding implementation.

The 368 unit tests and all 48 frozen corpus cuts pass.

## Reproduction

Reuse the pinned [Vocos assets](neural-vocoder-alternatives.md), the
band-anchor model, and the pitch-matched study's `cache.pt`.

```sh
r=local/text-clock-flow
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.text_clock_flow "$parent" local/vocos-pitch-matched/cache.pt "$r/fit"
python -m experiments.neural.text_clock_flow "$parent" local/vocos-pitch-matched/cache.pt "$r/fit" \
    --sampling-screen
models=(--model parent "$parent")
for arm in direct flow sample; do
    for seed in 1001 1002; do
        name=$arm-$seed
        models+=(--model "$name" "$r/fit/$name.pt")
    done
done
python -m experiments.evaluation.willows_panel "$s/secret-agent-v2/book.txt" "$r/secret-frozen" \
    --edition secret-agent --protocol experiments/protocols/secret-agent-text-clock-flow.json \
    "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/seacole/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol experiments/protocols/seacole-inverted-mel.json \
    "${models[@]}"
```

Verify both frozen manifests and the unchanged controls and gains
before using `willows_score --movement --harmonics --mel-breakdown`.
Locate the Secret Agent reference with the pinned `small-en` model.
For Seacole reuse `--aligned-reference local/vocos-inverted-mel/seacole-scored`.
Average both seeds in each passage before paired 10,000-draw
passage bootstraps using seed 10011002.
