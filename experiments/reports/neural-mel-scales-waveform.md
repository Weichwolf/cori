# Early Mel conditioning with a waveform loss

The [late Mel residual](neural-mel-scales.md) raised spectral distance and
harmonicity error on reserved narration. An individual blind listener
rejected both clips in all three new-text comparisons of auxiliary and
hierarchical conditioning. This study moves the learned correction ahead
of the frozen acoustic decoder blocks, where its representation can use
the existing temporal convolutions. The test retains the word and phone
grouping inspired by [Abbas et al.](https://arxiv.org/abs/2106.15649).

## Matched design

Compare predictions on the frame clock with word-to-phone conditioning.
Both use the same intermediate word and phone Mel losses, the same frozen
parent, a matched 94,720 fitted parameters and a zero initial correction.
The correction is bounded to .25 per hidden component and applied during
speech. As in the earlier experiment, use 191 chapter-separated inventory
fitting passages and 52 inner passages. Alternate between text-predicted
and matched phone clocks. Keep the original Mel targets at frame, phone
and word scales.

Fit the two architectures with and without waveform supervision at seeds
873 and 874 for 180 updates, with batches of four and AdamW at .0005. Use
the same anchored Vocos projection in the fit and at playback. Every third
update in the waveform arms, decode the first item and reanalyze its audio.
Add a .4 term for Mel distance from the corresponding inventory target
and a .35 term for deviation from the parent's harmonic-to-other-energy
ratios. Estimate harmonic masks using the same predicted F0 and omit
utterance edges and weakly voiced frames from the harmonic term. This
anchor constrains a proxy for periodic structure.

Choose the update from 40, 90 and 180 using frame Mel error plus .4 times
decoded-wave Mel error and .35 times harmonic drift on the same inner
material. The anchor is zero for a replay of the parent. All fits take
2.3–3.0 seconds after feature extraction on the RTX 3060, peaking at
588–672 MiB allocated.

```sh
r=local/mss-waveform
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.mel_scales "$p" prepare "$r/cache.pt" --decoder-input
python -m experiments.neural.mel_scales_waveform "$p" "$r/cache.pt" "$r/fit"
for weight in 0 .04 .12; do
    python -m experiments.neural.mel_scales_waveform "$p" "$r/cache.pt" "$r/sweep-$weight" \
        --mode hierarchy-wave --harmonic-weight "$weight"
done
```

## Inner results

On the predicted clock, selected frame and hierarchy fits without the
waveform term reach waveform Mel errors of .782–.787 natural-log units
from .796 for the parent. Harmonic drift reaches .232–.288. With the
waveform term and .35 anchor, the fits keep harmonic drift at .009–.022
and waveform Mel error at .795. The raw improvement on these inventory
passages therefore trades off against changed harmonic structure.

A degree-of-anchoring sweep reuses the hierarchy and waveform losses.
The table reports the two seeds in order on the inner predicted clock.
Selection uses the same harmonic drift penalty across weights.

| Training harmonic weight | Selected steps | Decoded-wave Mel MAE | Harmonic drift |
| ---: | ---: | ---: | ---: |
| 0 | 180 / 180 | .78580 / .78356 | .20481 / .25723 |
| .04 | 90 / 40 | .78787 / .78694 | .16416 / .18479 |
| .12 | 40 / 180 | .79410 / .79491 | .03603 / .03256 |
| .35 | 180 / 90 | .79527 / .79519 | .00934 / .01312 |

The lighter weights improve the target Mel objective and permit greater
deviation from the parent. On the inner checkpoint score no lower-weight
candidate surpasses the .35 hierarchy. The sweep uses inventory only.

## Reserved readings

Freeze the parent and all eight readers on a
[new primary Scarlet Letter panel](../protocols/scarlet-letter-mel-waveform.json)
from sections 13 and 26 and on the
[previous late-residual panel](../protocols/scarlet-letter-mel-scales.json).
Select new paragraph indices by hashed text position within 60–175 words,
excluding previously pinned passages. Verify the complete text, audio,
timing and gain manifests before opening reference recordings.
Run the same Vocos and existing UK alignment procedure for each reader.

Use `experiments.evaluation.willows_panel` with the parent and each
checkpoint under a distinct `--model LABEL PATH` argument. Score with
`experiments.evaluation.willows_score --harmonics` and the pinned protocol.
Use the local Whisper model to locate primary excerpts, and
`local/mss-pilot/scarlet-scored` as the earlier aligned reference. The
reference recordings are never available to inference.

All eight primary and ten prior passages pass the reference checks.
They contain 964 and 1,374 matched words respectively. Each model has
identical frozen timing and gain arrays for each passage. All 36 parent
audio and control files on the prior panel also match the late-residual
experiment byte for byte.

| Set | Reader | Mel distance, dB | Shared F0 error, cents | Strongly voiced HNR error, dB |
| --- | --- | ---: | ---: | ---: |
| Primary | Parent | 5.560 | 108.24 | 3.537 |
| Primary | Frame + Mel loss | 5.564 / 5.593 | 108.92 / 108.24 | 4.336 / 4.691 |
| Primary | Hierarchy + Mel loss | 5.576 / 5.593 | 108.24 / 108.92 | 4.447 / 4.727 |
| Primary | Frame + waveform loss | 5.561 / 5.555 | 108.24 / 107.57 | 3.547 / 3.540 |
| Primary | Hierarchy + waveform loss | 5.565 / 5.557 | 108.24 / 108.24 | 3.551 / 3.542 |
| Prior | Parent | 5.388 | 111.73 | 3.625 |
| Prior | Frame + Mel loss | 5.441 / 5.460 | 111.73 / 110.31 | 4.352 / 4.701 |
| Prior | Hierarchy + Mel loss | 5.448 / 5.464 | 111.73 / 110.31 | 4.392 / 4.778 |
| Prior | Frame + waveform loss | 5.393 / 5.394 | 111.73 / 111.73 | 3.645 / 3.642 |
| Prior | Hierarchy + waveform loss | 5.389 / 5.389 | 111.73 / 111.73 | 3.629 / 3.658 |

Medians use 5,868 and 8,505 common voiced points, with 2,266 and
3,270 strongly voiced harmonic measurements. Word timing medians are
25.37 and 23.56 ms for every reader. The waveform arms keep harmonicity
errors within .033 dB of the parent on both sets. They have lower
harmonicity errors than all Mel-only arms.

Compare both seeds together before averaging equally across passages.
The waveform hierarchy changes mean Mel error relative to the parent
by −.0002 dB on the primary panel and +.0001 dB on the prior panel.
The differences between the waveform hierarchy and frame arms are
+.0003 and +.0002 dB. All four 95% passage bootstrap intervals include
zero at 10,000 draws, seed 873. This residual fit preserves the parent
more closely when trained through the decoder. An architecture gain
over the parent remains unverified.

## Playback and listening

The seed-873 waveform hierarchy produced 5.016 seconds of standalone
22.05 kHz PCM in 4.514 seconds on CPU including startup. It emitted
the first PCM after 3.749 seconds with the input pipe still open.
Open-pipe and single-write playback produced the same 237,056 PCM
bytes. Stage the reference, parent and hierarchy examples for
`626-024`, the largest per-passage Mel regression for that seed and
arm on the new panel. Direct audio input was unavailable.
