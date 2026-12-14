# VITS acoustics on the learned speaking clock

The [word-and-gap predictor](neural-vits-word-timing.md) improved
timing while increasing mean held Mel distance. Start with seed 932
of that predictor and adapt the acoustic network to the speech it
generates at that pace. Use the same learned duration predictor for
every candidate and for the timed baseline.

## Acoustic supervision

Use the [frozen inventory alignments](neural-vits-text-prior.md#training-and-timing-controls)
from the text-prior study. Check the alignment source hash and verify
that both readers share the encoder, prior scale, posterior encoder,
flow and generator. Recompute the text prior mean and its duration
clock from the selected timed reader. Transfer each reference token's
Mel values to its new predicted length by interpolating inside that
token. The 960 fitting and 48 internal passages are disjoint by chapter.
The training split has 387,540 reference and 390,445 predicted frames.
The internal split has 17,730 and 18,258 frames. Preparation takes
7.3 seconds.

All arms fit a 37,056-parameter correction to the prior mean. Minimize
predicted-clock Mel L1 through the inverse flow and waveform decoder,
with .25 times the prior-space target loss and .12 times mean squared
correction. Joint fitting updates 302,720 additional parameters in the
final two generator upsampling stages and the output convolution. The
anchored arm also decodes the posterior mean on the original recording
clock. Give its reconstruction Mel loss weight .35. All other parts of
the reader are fixed.

| Arm | Trainable acoustic components | Additional reconstruction supervision |
| --- | --- | --- |
| Prior | Prior mean | — |
| Joint | Prior mean and final decoder stages | — |
| Anchored | Prior mean and final decoder stages | Posterior reconstruction on the recorded clock |

Use matched draws of three passages per update for seeds 941 and 942.
Train 210 updates with AdamW. Learning rates are .00035 for the prior
correction and .00006 for the updated decoder stages. Select among 50,
120 and 210 updates by internal predicted-clock Mel L1 plus .20 times
recorded-clock text-prior Mel L1 and .15 times posterior reconstruction
Mel L1. The prior correction folds into the existing projection.

| Arm | Selected updates 941 / 942 | Recorded-clock prior Mel L1 | Predicted-clock Mel L1 | Posterior Mel L1 |
| --- | ---: | ---: | ---: | ---: |
| Timed parent | 0 | .67797 | .80302 | .43271 |
| Prior | 210 / 210 | .67713 / .68107 | .78756 / .78864 | .43271 / .43271 |
| Joint | 210 / 210 | .65886 / .66446 | .75337 / .75488 | .44922 / .44724 |
| Anchored | 210 / 210 | .65457 / .65937 | .75691 / .75718 | .41677 / .41658 |

The anchored fit reduces predicted-clock Mel error by about six
percent while improving reconstruction on the recorded clock.
The joint fit gives the lowest predicted-clock loss and higher
posterior reconstruction error than the parent. Both train the same
last two of the three upsampling stages. Compare the exported weights
with the parent to audit the prior-mean and accessible decoder
tensors. The six fits take 24–45 seconds each on the RTX 3060, with
4,187 MiB peak allocated.

## Reserved readings

Predeclare nine [Scarlet Letter paragraphs](../protocols/scarlet-letter-vits-clock-acoustics.json)
from archive sections 7, 15 and 20. Select three unused paragraphs
of 50–140 words per section by SHA-256 rank under
`vits-clock-acoustics-v1:{section}:{index}`. Replicate on the eight
[Seacole paragraphs](../protocols/seacole-vits-text-prior.json).
Include the faster VITS parent from the text-prior study and the
timed reader from the word-timing study in both panels. Include
Cori + Vocos on Scarlet Letter. Reuse fingerprinted parent outputs
where available. Freeze every variant in both panels before
opening either reference for the current comparison. Use Piper
with zero noise and .4 s sentence silence. Check identical waveform
lengths between the timed parent and all six acoustic candidates
for every text before scoring.

Six of the nine Scarlet Letter paragraphs pass the reference alignment
audit, yielding 583 common words. Exclude 607-024 for a clipped endpoint,
620-047 for low alignment coverage and 620-046 for an 82-word reference
tier against an expected 81. All eight Seacole paragraphs pass and
contribute 1,551 common words. Score all candidates on the same words
within each panel. Mel distance uses level-normalized word crops.

| Reader | Scarlet Mel median / P90 (dB) | Seacole Mel median / P90 (dB) | Scarlet / Seacole word duration median (ms) |
| --- | ---: | ---: | ---: |
| Fast VITS parent | 5.969 / 7.987 | 5.612 / 7.659 | 50 / 40 |
| Timed VITS parent | 6.260 / 9.224 | 5.949 / 8.289 | 40 / 30 |
| Prior 941 | 6.188 / 9.059 | 5.949 / 8.234 | 30 / 30 |
| Prior 942 | 6.187 / 9.119 | 5.944 / 8.230 | 40 / 30 |
| Joint 941 | 6.126 / 8.722 | 5.794 / 7.995 | 40 / 30 |
| Joint 942 | 6.164 / 8.883 | 5.823 / 7.969 | 40 / 30 |
| Anchored 941 | 6.105 / 8.849 | 5.820 / 8.062 | 40 / 30 |
| Anchored 942 | 6.119 / 8.890 | 5.782 / 8.042 | 30 / 30 |
| Cori + Vocos | 5.324 / 7.346 | — | 20 / — |

Average both seeds within each passage, weight passages equally, and
draw 10,000 paired passage bootstrap samples for 95% intervals. The
timed parent's Mel distance exceeds the fast parent's by .503 dB on
Scarlet Letter and .437 dB on Seacole.

| Arm | Scarlet mean Mel change against timed baseline (dB) | Seacole mean Mel change against timed baseline (dB) |
| --- | ---: | ---: |
| Prior | −.062 [−.086, −.034] | −.024 [−.045, −.004] |
| Joint | −.167 [−.206, −.126] | −.170 [−.191, −.149] |
| Anchored | −.199 [−.229, −.167] | −.183 [−.204, −.163] |

Anchored fitting recovers 40% and 42% of the added Mel distance at the
learned pace. Its remaining mean distance above the fast parent is
.304 and .253 dB. Relative to that fast parent, mean word duration
error falls by 15.7 and 11.6 ms, and mean gap error by 10.1 and 7.4 ms.
Aligned mean word duration errors differ by less than .5 ms from the
timed baseline on each panel, and all six candidates produce exactly
the same sample count as that baseline for every reserved text.

| Reader | Median F0 error, Scarlet / Seacole (cents) | Median HNR error, Scarlet / Seacole (dB) | Impulse flags, Scarlet / Seacole |
| --- | ---: | ---: | ---: |
| Fast VITS parent | 116.2 / 101.9 | 4.10 / 4.07 | 1 / 8 |
| Timed VITS parent | 119.4 / 102.2 | 4.04 / 3.67 | 1 / 11 |
| Prior 941 | 119.4 / 101.9 | 3.97 / 3.61 | 1 / 10 |
| Prior 942 | 119.4 / 102.5 | 3.96 / 3.64 | 2 / 11 |
| Joint 941 | 122.8 / 103.4 | 5.17 / 5.02 | 8 / 17 |
| Joint 942 | 121.1 / 103.7 | 5.39 / 4.97 | 2 / 30 |
| Anchored 941 | 120.8 / 101.3 | 4.57 / 4.05 | 4 / 19 |
| Anchored 942 | 120.8 / 102.5 | 4.44 / 4.14 | 7 / 24 |
| Cori + Vocos | 117.4 / — | 3.64 / — | 2 / — |

The F0 comparison uses 2,957 and 8,666 common voiced points. The
harmonics-to-noise ratio (HNR) analysis uses 1,270 and 3,708 common
points with strong reference periodicity. The reconstruction anchor
reduces the HNR error relative to joint fitting, while both approaches
raise error relative to the timed parent. Both decoder updates also
increase the total number of automatically flagged impulses. The
impact on listening quality and voice identity remains unverified.

## Playback and listening

Standalone CPU inference for anchored seed 941 produces 9.311 seconds
of fresh speech in 1.097 seconds. Live playback sends the first PCM
after .814 seconds and returns the same 428,264 PCM bytes as the WAV
render. The strongest and weakest level-matched cases by seeded mean
Mel gain are 615-027 and 615-011 on Scarlet Letter and 715-008 and
717-007 on Seacole. Two new blind pairs compare the anchored reader
with the timed parent on new prompts at the same loudness and pace.
The native audio transport omitted the audition samples, so no
personal listening verdict is available. The default reader remains
the current production model.

## Reproduction

Use the [Piper pilot environment](neural-vits-pilot.md#environment-and-fitting),
the [text-prior alignment cache](neural-vits-text-prior.md#reproduction),
and the [word-and-gap timing checkpoints](neural-vits-word-timing.md#reproduction).

```bash
. local/env.sh
r=local/vits-clock-acoustics
p=local/vits-text-prior
w=local/vits-word-timing
source=local/vits-waveform-coverage/window-32768/metrics/version_1/checkpoints/coverage-02.ckpt
parent="$w/fit/word-gaps-932.ckpt"
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"
mkdir -p "$r"
python -m experiments.neural.vits_clock_acoustics prepare \
    "$parent" "$source" "$p/prepared.pt" "$r/cache.pt"
python -m experiments.neural.vits_clock_acoustics fit "$parent" "$r/cache.pt" "$r/fit"
mkdir -p "$r/onnx"
for checkpoint in "$r"/fit/*.ckpt; do
    name=$(basename "$checkpoint" .ckpt)
    out="$r/onnx/$name.onnx"
    python -m piper_tts.train.export_onnx --checkpoint "$checkpoint" --output-file "$out"
    cp "$w/onnx/word-gaps-932.onnx.json" "$out.json"
done
```

Freeze the fresh Scarlet Letter panel with `vits_panel.freeze`, the anchor
.35 seed 853 Cori + Vocos reader and both VITS parents. Reuse the
fingerprinted VITS parents from `$w/seacole/frozen` via
`vits_panel.extend_frozen`. Add the new ONNX variants to both panels
with the same method. Preserve the exact VITS sample counts at the
learned pace. After the two complete panels are frozen, locate the new
Scarlet Letter references with `willows_score.references`. Use
`$p/seacole-reference` for Seacole. Score via `vits_panel.alignment_input`
and `realign_book.realign` with the UK aligner.

Compute F0 on twelve normalized time points in each common word,
using `compare_book.spectral_measure`, then retain points voiced by
the entire comparison. Estimate HNR using the inventory evaluator's
cross-correlation settings at five points per word. Keep points with
at least 10 dB reference HNR and finite measurements from all readers.
Compare paired passage means with bootstrap seed 941942.
