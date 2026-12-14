# Waveform periodicity and transient supervision at the learned VITS pace

The [clock acoustics study](neural-vits-clock-acoustics.md) recovered
about two fifths of the spectral loss at the learned pace. Its decoder
updates increased harmonicity errors and isolated impulse flags. This
study fits waveform-level objectives alongside the anchored spectral
loss. The duration predictor and decoder architecture are fixed.

## Fitting

Use the same 960 fitting passages across 111 chapters and 48 internal
passages across 12 disjoint chapters. Recheck each recording's hash,
track, sample rate, encoding and length against the original inventory.
Measure waveform statistics every 256 samples on the aligned recording
and interpolate the statistics inside each matched token onto the
predicted clock. Audio samples never cross from the recorded clock to
the predicted clock. The waveform targets have 186,896 and 8,586 eligible
periodicity frames in the fitting and internal splits, before removing
the eight frames at each passage edge.

Periodicity uses the peak normalized correlation of a 512-sample anchor
with offsets of 50–276 samples, approximately 80–441 Hz at 22.05 kHz.
Compute the denominators from local sums of squares after removing the
window means. Convert the peak to log odds and use a smooth L1 loss on
frames with mapped correlation of about .86 or higher and RMS level of
at least .007. Search the period of each waveform separately. This loss
can supervise regular vibration when the generated and recorded pitches
differ. It does not teach the reference pitch. The transient term
penalizes the amount by which the log ratio of peak to RMS first
difference exceeds the corresponding recording statistic plus .12.
The term can reduce isolated spikes without applying a cost to a
transient already present at that position in the recording.

| Arm | Learned-clock waveform detail loss |
| --- | --- |
| Anchored | Spectral and posterior reconstruction control |
| Periodic | Control plus .08 times the periodicity cost |
| Periodic + transient | Periodic plus .12 times excess peak-to-RMS slope |

Retrain the anchored control on the same draws for each seed. Preserve
the previous 210-update budgets, three-passage batches, seeds 941 and 942,
learning rates .00035 and .00006, and 37,056 prior and 302,720 decoder
parameters. Use the same internal checkpoint criterion across the three
arms, with the previous Mel terms plus .08 times the periodicity cost
and .12 times the transient cost at steps 50, 120 and 210.

| Arm | Predicted-clock Mel L1 | Posterior Mel L1 | Periodicity cost | Transient cost |
| --- | ---: | ---: | ---: | ---: |
| Timed parent | .80302 | .43271 | .49075 | .04724 |
| Anchored | .75664 / .75820 | .41702 / .41670 | .48715 / .49878 | .06572 / .06719 |
| Periodic | .75713 / .75802 | .41787 / .41676 | .44234 / .43922 | .05809 / .06398 |
| Periodic + transient | .75826 / .76156 | .41797 / .41871 | .43180 / .43946 | .03567 / .04061 |

All fits select step 210. Individual runs take 44–52 seconds on the
RTX 3060, with 4,264 MiB peak allocated. Relative to the rerun anchors,
the combined arm reduces internal periodicity cost by roughly 12%
and transient cost by roughly 43%, with up to .0034 additional
predicted-clock Mel L1. Inspect checkpoint tensors to confirm that
all six exports retain the timed parent's duration weights, prior
scale, encoder and flow. Changes are confined to the prior mean and
trainable decoder layers.

## Held reading

Reserve [twelve Scarlet Letter passages](../protocols/scarlet-letter-vits-waveform-detail.json)
across archive sections 1, 3, 12 and 25. In each section choose the three
lowest SHA-256 ranks of previously unused paragraphs containing 65–145
words, using `vits-waveform-detail-v1:{section}:{index}`. Replicate on
the eight [Seacole passages](../protocols/seacole-vits-text-prior.json).
Include the fast and timed VITS parents and the anchored controls in both
panels. Include Cori + Vocos in Scarlet Letter. Hash every generated
waveform before opening reference audio for scoring, and require exact
sample counts between the learned-duration readers for each text. Use
common aligned words and scoring settings as in the clock acoustics
study. The held HNR estimates use Praat cross-correlation and are separate
from the training proxy and from impulse flags.

Nine Scarlet Letter paragraphs pass reference alignment and contribute
919 common words. Exclude 612-008 for low anchor coverage, 625-009 for a
missing endpoint and 612-007 for an 80-word reference tier against the
expected 79. All eight Seacole paragraphs pass, with 1,551 common
words. Score F0 at 4,660 and 8,750 shared voiced points, and HNR at
2,003 and 3,694 common points with reference HNR of at least 10 dB.

| Reader | Median Mel distance, Scarlet / Seacole (dB) | Median F0 error, Scarlet / Seacole (cents) | Median HNR error, Scarlet / Seacole (dB) | Impulse flags, Scarlet / Seacole |
| --- | ---: | ---: | ---: | ---: |
| Fast parent | 5.883 / 5.613 | 126.4 / 102.5 | 4.003 / 4.066 | 2 / 8 |
| Timed parent | 6.267 / 5.949 | 137.0 / 102.5 | 3.565 / 3.664 | 4 / 11 |
| Anchored 941 | 6.087 / 5.796 | 135.0 / 103.7 | 3.794 / 4.024 | 9 / 24 |
| Anchored 942 | 6.062 / 5.794 | 137.0 / 103.7 | 3.924 / 4.202 | 11 / 41 |
| Periodic 941 | 6.089 / 5.810 | 123.7 / 106.6 | 3.543 / 3.640 | 5 / 8 |
| Periodic 942 | 6.125 / 5.796 | 129.9 / 103.7 | 3.543 / 3.657 | 9 / 12 |
| Periodic + transient 941 | 6.066 / 5.810 | 132.4 / 103.4 | 3.533 / 3.608 | 2 / 3 |
| Periodic + transient 942 | 6.128 / 5.830 | 160.6 / 105.0 | 3.562 / 3.814 | 0 / 4 |
| Cori + Vocos | 5.265 / — | 114.7 / — | 3.369 / — | 11 / — |

The paired estimates weight passages equally after averaging each arm's
two seeds. Intervals are 95% passage bootstrap intervals.

| Arm against anchored | Scarlet mean HNR error change (dB) | Seacole mean HNR error change (dB) | Scarlet mean Mel change (dB) | Seacole mean Mel change (dB) |
| --- | ---: | ---: | ---: | ---: |
| Periodic | −.337 [−.471, −.216] | −.436 [−.493, −.384] | +.001 [−.023, +.023] | +.017 [+.003, +.031] |
| Periodic + transient | −.337 [−.472, −.213] | −.433 [−.495, −.379] | +.028 [+.011, +.045] | +.029 [+.016, +.044] |

The periodicity term restores most of the HNR accuracy lost in the
anchored acoustic fit. Adding the transient term retains that recovery
and lowers automatically flagged peaks from 85 across the anchored runs
to nine across both books and seeds. The original readings have 105
flags on Scarlet Letter and 208 on Seacole. The detector identifies
isolated energy for audition and can also flag natural sounds. Keep
level-matched comparisons for 601-052 and 718-013, where the combined
arm removes several flags, and for 603-038 and 717-007, where the
combined arm gives the smallest spectral gains over the timed parent.

Median word duration errors stay at 40 and 30 ms for the timed readers.
The combined arm retains a mean Mel gain of .175 and .158 dB against
the timed parent at the same sample count, with increases of .028 and
.029 dB against the anchored arm. Pitch varies by seed, especially
combined seed 942 on Scarlet Letter at 160.6 cents. The periodic arm
has the more consistent F0 result on that panel. Both arms remain
research candidates.

## CPU playback

Read two new prompts about a bus and a blue scarf. The anchored and
combined seed 941 exports each produce 10.617 seconds across two WAVs
in about 1.5 seconds on CPU during concurrent evaluation. From a cold
process with stdin still open, each emits the first PCM in 1.1 seconds
or less. The complete PCM matches the corresponding separate files
with .4 seconds of inter-line silence inserted, and matches the same
stream reevaluated with stdin closed.

The bus and scarf prompts are available as randomized, level-matched
comparisons of combined seed 941 and its anchored control. The session
omitted the held audition and the alternate tool's audio transport
test. Personal listening and the perceptual interpretation of the
numerical changes remain open.

## Reproduction

Use the [Piper environment](neural-vits-pilot.md#environment-and-fitting)
and the [clock acoustics preparation](neural-vits-clock-acoustics.md#reproduction).
The waveform detail cache records the exact fingerprint of that clock cache.

```bash
. local/env.sh
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"
r=local/vits-waveform-detail
clock=local/vits-clock-acoustics/cache.pt
timed=local/vits-word-timing
mkdir -p "$r/onnx"
python -m experiments.neural.vits_waveform_detail \
    local/vits-waveform-coverage/data "$clock" "$r/detail.pt"
python -m experiments.neural.vits_clock_acoustics fit \
    "$timed/fit/word-gaps-932.ckpt" "$clock" "$r/fit" \
    --arms anchored periodic periodic-transient --waveform-detail "$r/detail.pt"
for checkpoint in "$r"/fit/*.ckpt; do
    name=$(basename "$checkpoint" .ckpt)
    out="$r/onnx/$name.onnx"
    python -m piper_tts.train.export_onnx --checkpoint "$checkpoint" --output-file "$out"
    cp "$timed/onnx/word-gaps-932.onnx.json" "$out.json"
done
```

Use `willows_panel.panel` with the two reserved protocols and
`vits_panel.freeze` with the new ONNX readers, the two timing parents,
and anchor .35 seed 853 Cori + Vocos on Scarlet Letter. Use
`vits_panel.extend_frozen` with the timed and fast parents from the
verified earlier Seacole panel. Verify both completed render manifests
before extracting Scarlet Letter references with
`willows_score.references` or reusing the pinned Seacole reference.
For Scarlet Letter, add `local/whisper-align/deps` to `PYTHONPATH` and
use the local `small-en` checkpoint to locate the selected paragraphs.
Prepare the comparisons with `vits_panel.alignment_input` and run
`realign_book.realign` using the UK pronunciation dictionary.
Use 10,000 paired draws of passages with bootstrap seed 941942.
