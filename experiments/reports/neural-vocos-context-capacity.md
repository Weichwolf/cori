# Scaling the Cori + Vocos acoustic context decoder

The [pitch-matched target study](neural-vocos-pitch-matched.md) found
substantial reconstruction headroom at fixed Vocos weights. Its
target correction had a small effect on new text. Test whether a
larger spectral decoder with whole-sentence context can use the
available supervision more effectively.

## Decoder and inventory

Freeze the complete anchor .35 seed 853 parent and its Vocos
projection. Add a neural residual on the parent's final Mel output.
The residual takes the parent's frame features and Mel forecast as
inputs. Use depthwise temporal convolutions with gated channel
mixing at the frame rate. Pool every eight frames (93 ms) for two
context layers and two four-head self-attention layers, then
broadcast and mix the context into the frame decoder. Use the same
depth, receptive field and output range at widths 192 and 384.

Zero the output projection at initialization. Limit additive
corrections to 1.5 log-amplitude units before applying the existing
voiced-envelope protection, which tapers lower bands and smooths
voiced changes. Apply the residual only on non-silence phones.
The new head runs through the normal checkpoint loader and per-sentence
CLI. The parent's timing, pronunciation, relative gain and waveform
decoder supply both candidate widths.

Fit 6,292 original four-book aligned units and add 3,722 Secret Agent
and 1,436 Seacole inventory units. Reserve the original neural
validation chapters and the additional 19 chapters of the earlier
text-clock internal split when forming the aligned fitting set.
Exclude the third history fold from fitting. The aligned internal
split contains 1,738 units. The text-derived frame cache contributes
395 fitting passages and 25 evenly spaced checks from 99 separately
held internal passages.

Train for 1,600 AdamW updates at .00025, with a 3,584-frame
budget and seeds 971 and 972. The original inventory supplies
three of every four aligned batches. Alternate the two additional
books on the other batches. Use recorded prosody on a quarter of
updates. Contrast the Mel and adjacent-frame costs on the text
clock every fifth update, with a differentiable waveform Mel loss
through Vocos and a harmonicity loss referenced to the parent.
Select by the same internal score from steps 150, 450, 900 and
1,600. Both widths draw the same passages for each seed.

## Reconstruction room with the acoustic constraint

On eight fitting-only passages from every fiftieth entry of the
text-clock cache, optimize a different Mel residual per passage for
20 AdamW updates at .065. Keep the same targets, frame range, speech
phones and waveform/harmonic losses. Compare the decoder's
voiced-envelope constraint with the same bounded residual applied
directly. The optimized variables have access to the recordings and
are only a reconstruction diagnostic.

| Input | Text-clock Mel cost | Decoded Mel cost | Harmonic drift |
| --- | ---: | ---: | ---: |
| Parent | .34889 | .79890 | .00000 |
| Free residual with envelope protection | .24722 | .68352 | .05944 |
| Free residual with amplitude bound only | .21892 | .62262 | .07355 |

The envelope constraint leaves room for lower errors on fitting
recordings. Use its observed harmonic drift to test a second
optimization setting at width 384. Permit the first .06 of harmonic
drift without penalty, and retain the original penalty above that
margin. Both seeds receive the same 1,600-update budget and the same
validation criterion as in the capacity comparison. This margin is
set before retrieving either reference panel.

On the same eight passages, direct waveform training of the width-192
head for 240 updates changes decoded Mel cost from .799 to .796.
When it instead learns the optimized protected residuals as spectral
targets for 400 updates, the decoded cost is .709. Its mean absolute
distance from those targets drops from .1846 to .0778. This is a
fitting-only test of optimization and capacity.

Scale the protected teachers to all 395 fitting passages. Optimize
free residuals for 20 updates in length-bucketed batches of four.
The same 28-frame mask at both waveform edges as in the text-clock
fit applies here.
Use the bounded residual and the same weighting of Mel, temporal
difference, waveform and harmonic costs as in the diagnostic.
Train two width-192 fits on the same sampled batches and update
budget as their original controls. Every fifth update also minimizes
.80 times the Mel distance to the cached teacher. The teacher cache
contains no internal or reserved passages and is used only by training.
Preparation takes 102 seconds across 251,257 frames. The decoded
Mel cost on these fitting batches falls from .77918 to .66203, with
.06125 harmonic drift. The optimizer sees the target recording at this
stage, so these costs measure reconstruction headroom.

## Internal results

Scores below average the fixed chapter-separated check batches.
The two entries in each cell are seeds 971 and 972.

| Arm | Added parameters | Selected steps | Aligned Mel cost | Text-clock Mel cost | Decoded Mel cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0 | .30746 | .33201 | .77952 |
| Width 192 | 2,489,168 | 900 / 1,600 | .30742 / .30728 | .33171 / .33155 | .77922 / .77916 |
| Width 384 | 9,770,192 | 900 / 450 | .30736 / .30740 | .33171 / .33167 | .77930 / .77922 |
| Width 384 with margin | 9,770,192 | 900 / 150 | .30722 / .30753 | .33105 / .33151 | .77835 / .77913 |
| Width 192 with distillation | 2,489,168 | 900 / 1,600 | .30734 / .30740 | .33161 / .33166 | .77915 / .77914 |

Peak allocation is 2,482 MiB for width 192 and 2,850 MiB for width
384. Full runs take 65–72 and 131–145 seconds per seed respectively,
with some concurrency on the RTX 3060. Every exported checkpoint
adds the spectral head and preserves all parent network tensors
exactly. The strongest internal waveform reduction is .0012
log-Mel units. The output changes are much smaller than the
improvements available by fitting per-passage residuals.

## Reserved readings

Use the [nine new Scarlet Letter paragraphs](../protocols/scarlet-letter-vocos-context-capacity.json)
from archive sections 7, 13 and 24. Choose the three lowest SHA-256
ranks under `vocos-context-capacity-v1:{section}:{index}` among
45–145-word paragraphs whose normalized word sequences have not
appeared in an earlier Scarlet Letter protocol. Replicate on the ten
[Seacole paragraphs](../protocols/seacole-inverted-mel.json). Freeze
the parent and the eight fitted models before opening either reference.

Seven Scarlet Letter paragraphs align for 650 common words. The
reference locator misses an endpoint in 624-024, and 607-022 has
a mismatched reference word tier. All ten Seacole paragraphs align
for 1,356 common words. Frame controls, gain envelopes and waveform
sample counts match across the nine readers on every text. None
reaches the PCM limiter.

| Arm | Scarlet median word Mel (dB) | Seacole median word Mel (dB) | Scarlet mean change against parent (dB) | Seacole mean change against parent (dB) |
| --- | ---: | ---: | ---: | ---: |
| Parent | 5.5820 | 5.3367 | — | — |
| Width 192 | 5.5769 / 5.5786 | 5.3263 / 5.3360 | −.0007 [−.0045, +.0028] | −.0035 [−.0049, −.0022] |
| Width 384 | 5.5786 / 5.5785 | 5.3299 / 5.3309 | +.0006 [−.0022, +.0037] | −.0028 [−.0047, −.0011] |
| Width 384 with margin | 5.5707 / 5.5726 | 5.3416 / 5.3230 | −.0031 [−.0103, +.0036] | −.0072 [−.0110, −.0038] |
| Width 192 with distillation | 5.5768 / 5.5779 | 5.3380 / 5.3315 | +.0004 [−.0016, +.0021] | −.0044 [−.0063, −.0029] |

Average both seeds within each passage and weight passages equally.
Intervals are descriptive 95% paired passage bootstraps. Wider
capacity changes mean Mel distance by +.0013 and +.0008 dB relative
to the smaller arm. Distillation changes it by +.0010 and −.0009 dB
relative to its matched-width control. Both distillation intervals
include zero. The largest point gain versus the parent is .0072 dB
in Seacole from the wide fit with the allowed margin.

F0 comparisons use 4,123 and 8,779 common voiced points. The parent
has median errors of 117.8 and 96.2 cents. Every fitted reader's
median is within 1.7 cents of its parent's value, and mean changes in
strong-point HNR remain within .008 dB of the parent on both panels.
Median word duration error is identical across readers at 22.93 and
20.84 ms. Keep original-first auditions for 607-009 and 613-044 on
Scarlet Letter and 717-003 and 716-015 on Seacole, the largest
distilled gains and regressions against the small-head control.
The measured changes leave the acoustic gap to the recordings
essentially intact.

## CPU streaming

The parent and width-384 seed 971 read a new two-sentence prompt
about headphones and a missing charging cable in the offline Cori
CLI. Each produces 6.327 seconds of audio. With stdin open, the
first PCM arrives after 3.774 seconds for the parent and 3.925
seconds for the wide head. The fragmented input and WAV invocations
produce the same PCM bytes.

The session audio transport omitted the sample from the CPU run
and the held audition, leaving listening unverified.

## Reproduction

Use the [Vocos assets](neural-vocoder-alternatives.md), the
[band-anchor checkpoint](neural-vocos-band-anchor.md), the aligned
inventories and the [pitch-matched study's frame cache](neural-vocos-pitch-matched.md).

```bash
. local/env.sh
r=local/scale-acoustic-context
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
clock=local/vocos-pitch-matched/cache.pt
inventory=("$s/secret-agent-v2/inventory" "$s/seacole/inventory")
mkdir -p "$r"
python -m experiments.neural.acoustic_capacity "$parent" "$clock" "$r/fit" "${inventory[@]}"
python -m experiments.neural.acoustic_capacity "$parent" "$clock" "$r/margin" \
    "${inventory[@]}" --widths 384 --harmonic-margin .06
python -m experiments.neural.acoustic_capacity "$parent" "$clock" "$r/distilled" \
    "${inventory[@]}" --prepare-teachers "$r/teachers.pt"
python -m experiments.neural.acoustic_capacity "$parent" "$clock" "$r/distilled" \
    "${inventory[@]}" --widths 192 --teachers "$r/teachers.pt"
models=(--model parent "$parent")
for seed in 971 972; do
    models+=(--model "width-192-$seed" "$r/fit/width-192-$seed.pt")
done
for seed in 971 972; do
    models+=(--model "width-384-$seed" "$r/fit/width-384-$seed.pt")
done
for seed in 971 972; do
    models+=(--model "margin-$seed" "$r/margin/width-384-$seed.pt")
done
for seed in 971 972; do
    models+=(--model "distilled-$seed" "$r/distilled/width-192-$seed.pt")
done
python -m experiments.evaluation.willows_panel "$s/scarlet-letter-v2/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol experiments/protocols/scarlet-letter-vocos-context-capacity.json \
    "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/seacole/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol experiments/protocols/seacole-inverted-mel.json "${models[@]}"
```

Verify both manifests before using `willows_score` with
`--harmonics --mel-breakdown`. Reuse
`local/vocos-inverted-mel/seacole-scored` and locate the Scarlet
Letter paragraphs with the pinned `small-en` model. Use 10,000
paired passage bootstrap draws with seed 971972.
