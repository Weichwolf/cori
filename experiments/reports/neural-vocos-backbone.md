# Late Vocos backbone adaptation

Earlier Vocos fits changed the final Fourier projection while keeping its
eight ConvNeXt blocks fixed. The [pitch-matched acoustic study](neural-vocos-pitch-matched.md)
found substantial distance between reference speech and predictions made
with even measured timing, F0 and energy. This study tests whether adapting
the latest two vocoder blocks can reduce that distance and improve speech
decoded from text-derived Mel features.

## Matched fits

Use the same .35 seed 853 [band-anchor parent](neural-vocos-band-anchor.md)
and the chapter split of `retime_freeze.panel`. Keep complete passages of
70–1,000 native frames from the audited four-book inventory. Cache the
first six Vocos blocks on two inputs per passage. The measured input is
the source waveform's Mel spectrum. The reader input is the acoustic
model's prediction on aligned phones with measured F0, voicing and
energy. Both use the same source PCM waveform target. Two of every
three updates use the reader input.

Both arms update the shared magnitude and phase projection at .000035.
The backbone arm also updates the final two blocks at .00001. The final
normalization and the text and acoustic models stay fixed. Use three
whole passages per update, 900 updates and seeds 991 and 992. Omit
twelve frames at each edge when measuring losses so that variable
batch padding stays outside the two-block decoder and STFT context.

Optimize the waveform log-Mel error, .35 times log spectral error,
.35 times harmonic balance error at strong voiced points, .15 times
overall level error and .35 times drift from the parent's broad
spectral envelope. The spectral comparison stops at 7.5 kHz. The
harmonic comparison uses four bands from 125 Hz to 7.5 kHz on
frames with measured HNR at least 10 dB. Select checkpoints among 150,
450 and 900 updates by the same objective averaged over measured and
reader conditioning on separate inventory chapters.

## Internal reconstruction and text-clock transfer

Cache 395 fitting passages (2,965 seconds) and 99 internal passages
(740 seconds) in 80 seconds. The projection fits update 526,338
parameters in 14–15 seconds per seed and use up to 2,673 MiB peak allocated.
The backbone fits update 3,687,426 parameters in 18–19 seconds and use
up to 2,836 MiB. All four select the final update.

The following costs are in natural-log units. The last column uses the
[pitch-matched cache](neural-vocos-pitch-matched.md) from the same 99
internal passages. It replays frozen text-only Mel predictions and
compares the decoded waveform with recorded Mel on matched phone frames.
Remove the passage-average error before computing this diagnostic. The
other columns use the more favorable recorded phone clock.

| Decoder | Recorded input Mel MAE | Aligned reader Mel MAE | Aligned harmonic balance MAE | Text-only Mel MAE |
| --- | ---: | ---: | ---: | ---: |
| Parent | .20386 | .49538 | .31306 | .75554 |
| Projection 991 / 992 | .20231 / .20240 | .49310 / .49306 | .30116 / .30123 | .75591 / .75604 |
| Backbone 991 / 992 | .19476 / .19476 | .48757 / .48750 | .27705 / .27710 | .75779 / .75792 |

The extra blocks recover about 4.5% of the recorded-input Mel error
and 11.5% of aligned harmonic balance error against the parent.
The free text clock shows a small increase in Mel error for both seeds.
This difference in transfer appears before opening the reserved books.

## Held narration

Reserve nine [Scarlet Letter passages](../protocols/scarlet-letter-vocos-backbone.json)
from archive sections 15, 19 and 20. Choose the three lowest hashes
of `vocos-backbone-v1:{section}:{index}` per section among unseen
normalized passages of 45–145 words. Replicate on the ten fixed
[Seacole passages](../protocols/seacole-inverted-mel.json). Freeze five
readers on both panels before scoring either reference. The checkpoint
audit finds two changed tensors for the projection alone and 20 for
the projection with the two adapted blocks. The acoustic weights,
rendered controls and gain envelopes match the parent byte for byte
throughout.

Score seven Scarlet Letter passages with 574 matched words and all ten
Seacole passages with 1,356 words. The locator misses reference endpoints
for Scarlet Letter `615-039` and `620-039`. All 19 frozen passages keep
identical sample counts for each passage across models and stay below
the PCM limiter.

| Decoder | Scarlet median Mel (dB) | Seacole median Mel (dB) | Scarlet median F0 (cents) | Seacole median F0 (cents) |
| --- | ---: | ---: | ---: | ---: |
| Parent | 5.5048 | 5.3367 | 153.99 | 96.20 |
| Projection 991 / 992 | 5.4948 / 5.4974 | 5.3534 / 5.3516 | 153.99 / 152.86 | 96.20 / 96.20 |
| Backbone 991 / 992 | 5.5210 / 5.5162 | 5.3457 / 5.3474 | 152.53 / 152.86 | 95.32 / 95.67 |

| Mean error change against parent | Scarlet Mel (dB) | Seacole Mel (dB) | Scarlet HNR (dB) | Seacole HNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Projection | +.0000 [−.0011, +.0012] | +.0006 [−.0005, +.0017] | −.0778 [−.1007, −.0531] | −.0406 [−.0627, −.0192] |
| Backbone | +.0085 [+.0057, +.0112] | +.0015 [−.0023, +.0050] | −.1291 [−.1984, −.0413] | −.0977 [−.1545, −.0457] |

The HNR comparison uses 1,365 and 3,262 shared samples with reference
HNR of at least 10 dB. The backbone improves mean HNR error against
projection alone by .051 dB in Scarlet Letter and .057 dB in Seacole.
The Scarlet Letter interval includes zero. The mean word-average
spectral shape error increases by .017 and .011 dB against the parent.
Median duration error stays at 24.24 and 20.84 ms. The backbone shifts
mean F0 error by −1.19 and −.12 cents on 3,557 and 8,775 common points.

The high-frequency impulse detector on level-matched audio flags
20 and 51 isolated events for the parent, 16–17 and 40–43 for the
projection runs, and 25–31 and 58–63 for the backbone runs. These are
detector flags rather than confirmed audible clicks. Keep the
level-matched auditions of `620-027`, `619-027`, `718-014` and `719-012`
for the passage extremes by Mel change against the projection arm.

The additional blocks recover some harmonic detail on text-only input
and trade it for a small worsening of the spectral envelope and more
impulse flags. Retain the current default model. Three new-text pairs
between the parent and backbone seed 991 have been added to the blind
listening queue to check whether the differences matter perceptually.

## CPU playback

The parent and backbone seed 991 read new two-sentence dialogue about
a wireless microphone and a spare receiver using the ordinary offline
CLI. Each renders 7.535 seconds. The first PCM emerges after 4.04 and
3.99 seconds respectively in individual CPU runs with stdin open. In
each case the streamed bytes match the PCM from a separate WAV invocation.
The session audio interface omitted the rendered sample. Direct
listening remains unverified.

The 366 unit tests and all 48 frozen corpus cut checks pass.

## Reproduction

Use the [Vocos assets](neural-vocoder-alternatives.md), the band-anchor
parent and the audited corpus. The fit saves the two seeds of both arms.

```sh
r=local/vocos-backbone-adaptation
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.vocos_backbone "$parent" "$r/fit"
models=(--model parent "$parent")
for arm in projection backbone; do
    for seed in 991 992; do
        name=$arm-$seed
        models+=(--model "$name" "$r/fit/$name.pt")
    done
done
python -m experiments.evaluation.willows_panel "$s/scarlet-letter-v2/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol experiments/protocols/scarlet-letter-vocos-backbone.json \
    "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/seacole/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol experiments/protocols/seacole-inverted-mel.json \
    "${models[@]}"
```

Verify both frozen manifests and the identical controls and gains before
using `willows_score` with `--movement --harmonics --mel-breakdown`.
Locate Scarlet Letter references using the pinned `small-en` locator.
Use `--aligned-reference local/vocos-inverted-mel/seacole-scored` for
the previously frozen Seacole panel. Average the two seeds within each
passage, then resample whole passages 10,000 times per book with seed
991992 for descriptive paired 95% intervals.

For the impulse probe, apply `compare_book.impulses` to `.08*normalize(path)`
using `listening_pairs.normalize`. Count flags whose recurrence indicator
is false. Use the same normalization and threshold for all readers.
