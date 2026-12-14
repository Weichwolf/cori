# VITS pitch supervision on the learned speaking clock

The [waveform detail study](neural-vits-waveform-detail.md) improved
harmonicity and reduced isolated transient flags. Pitch error varied
by seed, including a large rise for combined seed 942 on Scarlet
Letter. Continue from the lower-error combined seed 941 and test
whether pitch and short-range motion targets help at the same pace.

## Training

Reuse the 960 fitting passages in 111 inventory chapters and 48
internal passages in 12 disjoint chapters. Extract Praat F0 every
256 samples from the exact hashed inventory waveforms. Keep 88–415 Hz
labels. Interpolate log F0 and voicing inside each matched token onto
the learned clock. During training, exclude partly voiced interpolation
points, weak or quiet frames and eight frames on each passage edge.
The two folds contain 222,630 and 10,261 mapped voiced points before
the waveform strength and edge filters.

Compute differentiable normalized autocorrelation from decoder PCM.
Score 227 candidate lags between 50 and 276 samples, discounting a
lag when its half or third has strong correlation. This makes a
repeated period compete with a shorter fundamental period. Use a
softmax with temperature .065 and cross entropy against a reference
target with .035-octave standard deviation. For motion supervision,
compare changes in the expected log pitch across six hops (69.7 ms),
using Huber loss and windows whose seven frames are all voiced.

| Arm | Added costs over the previous Mel, latent, harmonicity and transient objectives |
| --- | --- |
| Control | Continue the previous objective |
| Pitch | .045 times pitch cross entropy |
| Pitch + motion | Pitch plus .22 times motion Huber |

Continue the same model with 37,056 prior and 302,720 decoder
parameters at learning rates .00020 and .000025 and three passages
per update. Match sampled passages across the arms for seeds 951
and 952. Select among 50, 100 and 150 updates on the same combined
internal score, including pitch and motion for every arm. The
original text encoder, prior scale, flow, posterior and learned
duration head stay fixed. The extra targets affect fitting only.

| Arm | Selected steps | Predicted-clock Mel L1 | Pitch cross entropy | Motion Huber |
| --- | ---: | ---: | ---: | ---: |
| Warm start | 0 | .75827 | 7.43787 | .06636 |
| Control | 100 / 150 | .75604 / .75448 | 7.34866 / 7.47886 | .06586 / .06381 |
| Pitch | 150 / 150 | .75905 / .75847 | 6.13541 / 6.07854 | .06419 / .06404 |
| Pitch + motion | 150 / 150 | .75847 / .75807 | 6.12097 / 6.06303 | .06389 / .06320 |

The six fits take 35–40 seconds each on the RTX 3060 (4,286 MiB
peak allocated). Both pitch arms reduce the internal cross entropy
by about 18% relative to their controls. The additional motion loss
makes a smaller difference on its own training proxy. Audit the
exported weights against the warm model to check that only the prior
mean and the intended decoder layers change.

Check the actual decoded internal recordings independently with Praat
on the 8,384 eligible inventory points on the learned clock. The
cross-entropy gain corresponds to a much smaller change in measured
F0. This comparison uses the labels and chapters used for selection.

| Arm | Median F0 error (cents) | P90 F0 error (cents) | Eligible points with no measured pitch |
| --- | ---: | ---: | ---: |
| Warm start | 120.1 | 359.5 | 256 |
| Control | 119.8 / 119.6 | 357.0 / 381.5 | 250 / 244 |
| Pitch | 120.0 / 118.4 | 358.7 / 355.2 | 231 / 232 |
| Pitch + motion | 118.3 / 119.1 | 358.6 / 352.3 | 229 / 223 |

On the same 8,384 internal points, the correlation score's most likely
pitch improves from 123.9 to 121.3 cents median error between control
951 and pitch + motion 951. The probability within 75 cents falls
from .320 to .311, while the distribution becomes more diffuse
(mean `1 − sum(p²)` increases from .893 to .921). The reduction in
cross entropy accompanies a broader score distribution and a modest
movement of its peak. It is a weak proxy for measured pitch accuracy
in this continuation.

## Held reading

Reserve [nine Scarlet Letter paragraphs](../protocols/scarlet-letter-vits-waveform-pitch.json)
from archive sections 11, 15 and 22. Select the three lowest SHA-256
ranks of paragraphs of 60–115 words in each section under
`vits-waveform-pitch-v1:{section}:{index}`. Exclude normalized word
sequences already declared in any Scarlet Letter protocol, including
paragraphs declared under another archive part of the same chapter.
This audit replaced section 2 before any reference use or scoring.
Replicate on the eight
[Seacole paragraphs](../protocols/seacole-vits-text-prior.json).
Compare the six fits, their warm starting point, the timed and faster
VITS parents, and Cori + Vocos on Scarlet Letter. Freeze both completed
panels before retrieving references. Compare waveform sample counts
against the timing parent and score common aligned words with independent
Praat F0, speech-level-adjusted Mel distance and harmonicity.

Seven Scarlet Letter passages contribute 584 common words. Exclude
615-000 for a missing reference endpoint and 622-001 for low anchor
coverage. All eight Seacole passages pass and contribute 1,551 common
words. All six variants have the same sample count as the learned
timing parent for every one of the 17 predeclared passages.

| Arm against continuation control | Scarlet mean Mel change (dB) | Seacole mean Mel change (dB) |
| --- | ---: | ---: |
| Pitch | +.204 [+.165, +.253] | +.191 [+.161, +.233] |
| Pitch + motion | +.198 [+.147, +.257] | +.196 [+.168, +.234] |

Intervals are 95% paired passage bootstrap ranges. Average seeds within
each passage and weight passages equally. Both pitch objectives reverse
the warm model's spectral benefit over the original timed parent on
both books.

| Arm against continuation control | Scarlet mean F0 error change (cents) | Seacole mean F0 error change (cents) | Scarlet mean motion error change (cents) | Seacole mean motion error change (cents) |
| --- | ---: | ---: | ---: | ---: |
| Pitch | −2.95 [−6.59, +.13] | −1.17 [−3.15, +.51] | +1.39 [−.45, +3.33] | −.21 [−1.07, +.90] |
| Pitch + motion | −2.65 [−7.37, +1.25] | −.77 [−2.77, +.96] | +2.20 [−.09, +4.36] | −.37 [−1.12, +.58] |

The F0 comparison uses 3,163 and 8,799 common voiced points. Motion
uses 1,483 and 4,318 common within-word differences. The pitch arms
reduce the F0 error point estimate relative to the continued control on
both books. Intervals include zero, and on Seacole both means exceed
the warm model's error. The additional motion loss increases the
motion error point estimate in Scarlet Letter. Cori + Vocos has
a pooled median F0 error of 107.6 cents and 5.41 dB median Mel
distance on the new Scarlet panel. The pitch arms reach 131.5–133.2
cents and 6.35–6.45 dB there.

Mean HNR error on 1,336 and 3,721 common strongly harmonic points
falls by .08 and .10 dB in the pitch arm and by .07 and .13 dB in
the pitch + motion arm. Impulse flags remain at zero across all fits
and both controls in Scarlet Letter, and at one to three per fit in
Seacole. The pitch + motion arm's largest passage-level spectral
regressions against its controls are 611-004 (+.36 dB) and 717-007
(+.31 dB). The smallest are 615-032 (+.11 dB) and 718-013 (+.14 dB).
Keep their level-matched auditions. The held spectral cost and
uncertain pitch transfer favor keeping the earlier waveform detail
checkpoint for further development.

## CPU playback

Use new prompts about a courier and a museum. Both pitch + motion 951 and
control 951 render 9.857 seconds across two separate WAV files. On CPU
during the evaluation, the pitch candidate takes 1.26 seconds and emits
the first PCM after 1.07 seconds with stdin still open. The control takes
1.56 seconds and also emits the first PCM after 1.06 seconds. The raw
stream matches the WAV samples with the configured .4 seconds of
silence inserted between the two inputs.

The session omitted both a new-text sample and the held audition of
611-004, leaving perceptual confirmation open.

## Reproduction

Use the [Piper environment](neural-vits-pilot.md#environment-and-fitting)
and the [waveform detail preparation](neural-vits-waveform-detail.md#reproduction).

```bash
. local/env.sh
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"
r=local/vits-waveform-pitch
clock=local/vits-clock-acoustics/cache.pt
timed=local/vits-word-timing
detail=local/vits-waveform-detail
mkdir -p "$r/onnx"
python -m experiments.neural.vits_waveform_pitch prepare \
    local/vits-waveform-coverage/data "$clock" "$r/pitch.pt"
python -m experiments.neural.vits_waveform_pitch fit \
    "$timed/fit/word-gaps-932.ckpt" "$detail/fit/periodic-transient-941.ckpt" \
    "$clock" "$detail/detail.pt" "$r/pitch.pt" "$r/fit"
for checkpoint in "$r"/fit/*.ckpt; do
    name=$(basename "$checkpoint" .ckpt)
    out="$r/onnx/$name.onnx"
    python -m piper_tts.train.export_onnx --checkpoint "$checkpoint" --output-file "$out"
    cp "$timed/onnx/word-gaps-932.onnx.json" "$out.json"
done
```

Follow the reference-scoring procedure of the waveform detail study.
Use its verified Seacole warm, fast and timed files and the fresh
Scarlet Letter protocol above. Derive F0 from twelve equally spaced
phase points per common word on each rendition's own word clock.
Compute motion error from the difference of each pair of voiced phase
points spaced three steps apart within that word.
