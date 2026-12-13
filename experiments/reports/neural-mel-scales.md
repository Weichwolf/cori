# Word and phone Mel conditioning

[Abbas et al.](https://arxiv.org/abs/2106.15649) predict word and phone Mel
spectra before predicting each frame. Their word-to-phone-to-frame
variant improved listeners' ratings on their first voice. Adding a
sentence spectrum did not improve the ablation. We test the word and
phone part of the design on Cori using a small residual network over
the existing acoustic decoder. The training targets are mean log-Mel
frames from aligned inventory speech, and the speech at inference
comes entirely from text.

## Matched fitting

Use the same Vocos reader and decoded phone controls in three models
with 83,856 fitted parameters each. All begin from a zero frame
correction. Leave the previously trained acoustic, prosody, timing and
Vocos weights fixed. Apply trained corrections only during speech and
bound the frame residual by .8 natural-log amplitude.

- **Frame** predicts intermediate Mel-shaped features on the frame clock
  and trains the final frame correction.
- **Auxiliary** uses the same frame-clock decoder and adds losses against
  the original word and phone means, pooling the corresponding
  intermediate predictions for the losses.
- **Hierarchy** predicts a single spectrum from each word's pooled
  features, uses the word prediction to condition each phone's
  prediction and feeds both predictions to the frame decoder. Its
  supervision matches the auxiliary model.

The cache uses 191 fitting and 52 inner passages, divided by inventory
chapter. Match phones only within words with the same complete
pronunciation. Use rank alignment inside each phone for frame targets
and compute original word and phone means before remapping durations.
Alternate minibatches on the predicted and matched-phone clocks.
The retained fitting frames number 66,474 and 67,912 respectively, and
inner frames number 18,268 and 18,049.

Run 400 updates per fit at seeds 871 and 872, batch size six and
AdamW learning rate .00055. Use frame absolute error plus .25 times
level-centred envelope error and .12 times mean squared departure
from the parent on active frames. Add word and phone losses at .30
each for the two supervised models. The common selection metric is
.75 frame error plus .25 envelope error, averaged over the two inner
clocks. Each fit takes 2.6–4.3 seconds with 390–393 MiB peak allocated
after feature extraction on the RTX 3060.

| Reader | Selected updates | Text-clock frame Mel MAE | Matched-clock frame Mel MAE | Text-clock word MAE |
| --- | --- | --- | --- | --- |
| Parent | — | .7510 | .7130 | .4603 |
| Frame | 400 / 400 | .7376 / .7391 | .7020 / .7029 | — |
| Auxiliary | 400 / 250 | .7391 / .7403 | .7027 / .7038 | .4509 / .4496 |
| Hierarchy | 400 / 400 | .7392 / .7403 | .7028 / .7038 | .4508 / .4555 |

These are inventory reconstruction metrics in natural-log Mel units.
Coarse supervision improves the intermediate word targets. The frame-only
model has the lowest inner frame error at both seeds. Its intermediates
have no word target, so word MAE is omitted for that arm.

```sh
r=local/mss-pilot
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.mel_scales "$p" prepare "$r/cache.pt"
python -m experiments.neural.mel_scales "$p" fit "$r/cache.pt" "$r/fit"
```

## Text-only evaluation

Freeze parent and both seeds of every arm on the new
[Scarlet Letter paragraphs](../protocols/scarlet-letter-mel-scales.json)
and [Seacole XIX](../protocols/seacole-vocos-projection-parts.json).
Select primary paragraphs from unused indices in Scarlet Letter
sections 17, 20 and 23 by the text alone. Reuse Seacole as a development
control. Check identical timing and gain data and open reference
recordings after all outputs are frozen.

Use `experiments.evaluation.willows_panel` and
`experiments.evaluation.willows_score` with the two protocols.
Pass the same parent and six produced checkpoints as separate
`--model LABEL PATH` arguments to both freeze commands. Use the
existing local Whisper model to locate the new passages and the
UK MFA dictionary to align them. Whisper only locates the audio.
Use `local/vocos-projection-parts/seacole-scored` as the aligned
reference for the Seacole control.

The eligible references cover ten Scarlet Letter paragraphs with
1,374 matched words and eight Seacole paragraphs with 895. All seven
readers have byte-identical timing and gain arrays.

| Set | Reader | Mel distance, dB | Shared F0 error, cents | Strongly voiced HNR error, dB |
| --- | --- | ---: | ---: | ---: |
| Scarlet Letter | Parent | 5.388 | 110.13 | 3.634 |
| Scarlet Letter | Frame | 5.494 / 5.488 | 113.56 / 111.73 | 4.753 / 4.679 |
| Scarlet Letter | Auxiliary | 5.492 / 5.491 | 113.19 / 111.73 | 4.768 / 4.588 |
| Scarlet Letter | Hierarchy | 5.495 / 5.497 | 113.19 / 112.95 | 4.756 / 4.664 |
| Seacole | Parent | 5.302 | 87.31 | 3.594 |
| Seacole | Frame | 5.417 / 5.407 | 89.95 / 89.95 | 4.686 / 4.435 |
| Seacole | Auxiliary | 5.393 / 5.395 | 87.68 / 88.80 | 4.593 / 4.469 |
| Seacole | Hierarchy | 5.399 / 5.409 | 88.80 / 88.80 | 4.678 / 4.369 |

The table shows pooled medians and lists the two seeds in order.
Timing medians for all readers are 23.56 ms on Scarlet Letter and
22.79 ms on Seacole. The parent leads all three fit arms on spectral
distance and strongly voiced HNR error. Relative to frame-only fitting,
the hierarchy changes mean matched-word Mel error by +.004 dB on
Scarlet Letter and −.001 dB on Seacole with equal passage weights.
Auxiliary supervision and explicit hierarchy have no material advantage
in this residual experiment. The lower inventory errors fail to transfer
to the reserved waveform comparison. The next acoustic experiment should
test the hierarchy inside the decoder with waveform supervision.

Three new prompts have blind hierarchy-versus-auxiliary pairs at
seed 871. The worst fresh hierarchy-versus-parent mean Mel difference
for that seed is in `617-000`. The corresponding original and synthesized
clips were staged for review. Direct audio input was unavailable.

## CPU playback

A hierarchy checkpoint loaded via the standard Python CLI produced
5.46 seconds of speech in 4.41 seconds including startup on CPU.
In a separate run the first PCM arrived in 3.78 seconds while the
input pipe stayed open. All 263,168 PCM bytes matched when the same
text was sent in a single write.
