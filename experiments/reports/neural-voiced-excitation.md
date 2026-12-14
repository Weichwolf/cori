# Does adding air remove the synthetic timbre?

Keep Vocos Anchor. In level-matched listening, a little extra diffuse sound
occasionally softened a vowel. The same smooth, slightly glassy quality
survived, and stronger settings introduced audible grain. No reader promotion
or listener ballot. The following names identify experimental checkpoints.

## Inventory screen

Freeze Anchor and predict 32 gains and/or diffuse fractions from 512 Vocos
features per frame. A SiLU layer of width 48 or 128 feeds a zero-initialised
projection. Each group of 16 Fourier coefficients gets gain exp(0.35 tanh(g))
and complex Gaussian noise scaled by group RMS and r = 0.5 sigmoid(z − 2).
Multiply the original by sqrt(1 − r²) before summing. Leave Nyquist alone.
Overlapping blocks index the same noise array seeded from the window text.

Use the existing inventory split of 191 complete units for fitting and
52 for selection, aligned phones and measured pitch, voicing and power.
AdamW at 0.001, four units per step, gradient norm cap 1, seeds 1601 and
1602. Compare shape + 0.65 harmonic balance + 0.35 motion + 0.2 level at
25, 75, 150, 300 and 600 steps with fixed validation noise. Eight fits
covered gain alone (48), noise alone (48) and both widths jointly. Noise
alone reverted almost exactly to baseline. Joint 128 seed 1602 improved
from 0.7530 to 0.7404 versus 0.7568 for Anchor.

Six further fits excluding gain alone added 10 times squared error on r.
The target estimates excess periodicity from the difference in inverse
linear harmonics-to-noise ratios (HNR), scaled by 1.5, clipped to [0, 0.16]
and square rooted. Zero outside reliable frames (source ≥6 dB and decoded
≥10 dB). This is a heuristic. Joint 128 seed 1602 improved from 0.8137 to
0.7951 on this separate objective.

All selected heads peaked at 600 steps. Gain and Joint use the first
screen (48 and 128), Noise and Air use supervised noise 48 and joint 128.
All use seed 1602 except Repeat, which replicates Air with seed 1601.

## Text-only development

Reserved 22 previously unused paragraphs in ed24c24. Froze all 132
outputs before scoring either book. Verified manifests, identical controls
and gain arrays across all readers. Missing text endpoints (824-050,
607-019) and low anchor coverage (825-016, 615-020) left 8 Moving Pictures
and 10 Scarlet Letter passages. Alignment served only to locate speech.
Median errors in dB on 230 and 212 words and 561 and 511 shared strong
voiced samples respectively follow.

| Reader | Moving Mel | Moving HNR | Scarlet Mel | Scarlet HNR |
|---|---:|---:|---:|---:|
| Anchor |5.421|3.822|5.569|3.923|
| Gain |5.448|4.021|5.649|3.769|
| Joint |5.467|3.965|5.657|3.912|
| Noise |5.431|3.771|5.566|3.855|
| Air |5.477|3.985|5.671|3.929|
| Repeat |5.472|3.892|5.643|3.905|

Median HNR for original, Anchor and Air was 20.16, 18.35, 17.89 dB
and 19.37, 18.08, 17.65 dB. Both books already had less periodic
synthetic speech. Pitch errors for Anchor were 132 and 116 cents and
word duration errors 25 and 22 ms. Air left durations unchanged.

## Fixed phone clock diagnostic

On 21 internal passages overlapping model selection, measured controls
made Anchor more periodic than the reference (19.90 vs 18.44 dB).
Air reduced that to 19.32 and improved mean HNR absolute error from
3.145 to 2.998 dB. Adjacent frame motion rose from 2.597 to 2.744
against 3.537 dB in recordings. Mel error rose from 4.338 to 4.382 dB.

To explain the reversal, keep aligned phone timing, replace individual
predicted controls with measured ones, and use Anchor throughout.
For pitch alone retain predicted pitch when measured F0 is unavailable.
The table averages per-passage measurements on strong voiced frames.
This run uses a shared mask across the seven new signals, so the
measured-control row differs slightly from the head comparison.

| Input | Mel error | Median HNR | HNR error | Frame motion | Spectral second difference |
|---|---:|---:|---:|---:|---:|
| Recording |0|18.525|0|3.507|8.359|
| Measured Mel |1.617|18.991|2.086|3.279|8.635|
| Predicted |6.498|18.405|3.714|2.492|5.905|
| Measured pitch |4.744|19.304|3.375|2.532|6.244|
| Measured voicing |6.526|18.749|3.474|2.502|6.033|
| Measured energy |6.319|19.371|3.321|2.571|6.281|
| All three measured |4.331|19.941|3.128|2.567|6.514|

The controls alone can reverse the direction of the HNR discrepancy on
the same material. Pitch accounts for the largest single reduction in
Mel error. Even all three together leave substantial missing motion
and spectral detail. Prioritise acoustic prediction on model-generated
controls, with measured Mel reconstruction as a positive control.

## Listening and playback

One listener, level matched. Six shuffled four-way prompts yielded
inconsistent preferences. Noise slightly softened “Her mother”, Air
worked on “deep breath”, and Anchor on “warm wind”. The whispered
instruction was read in normal voice throughout. In a further four
shuffled CPU prompts, doubling the odds in Air's sigmoid sometimes
softened “please don't wake him”. Quadrupling them added a metallic
grain on Anna and Eleanor. These are small uncertain effects.

Compared original, Anchor and Air around the largest Air word error
in passages with best and worst change in mean absolute HNR error and
highest passage mean Mel error per book. Also heard Repeat on Scarlet.
In 825-017 and 821-001 the synthetic breath was audible but the pace
and vowel texture were unusually uniform. The consonants in “asked
Ruth” ran together (822-020). In 620-020 and 615-050 the British
voice was recognisable yet thin and less animated. In 619-013 both
seeds missed the expressive lift on “And about what?”. No obvious
clicks or loops in these clips. On inventory 03-0032-8 and 348-0017-0,
measured pitch recovered much of the inflection on “perhaps” and
“overwork”. A smooth synthetic sheen persisted even with all three
controls. Measured Mel through the same decoder sounded much closer.

Air streamed 13.62 s in 2.58 s on one CPU thread. Byte-fragmented
text produced identical PCM. Full versus block GPU decoding differed
by up to 4.49 PCM counts. No controlled speed ranking or Core ML test.

## Reproduce

Use a fresh local directory and the Anchor checkpoint from the
[reader recipes](../../docs/readers.md). The isolated word caches
are optional and only used after freezing both books.

```bash
set -eu
. local/env.sh
r=local/voiced-excitation
python -m experiments.neural.voiced_excitation "$r/fit"
python -m experiments.neural.voiced_excitation "$r/supervised" --supervised
python -u -m experiments.evaluation.voiced_excitation "$r" --seed 1631
opts=(--model anchor local/cori-speech/neural/vocos-anchor.pt)
for m in gain joint noise air repeat;do opts+=(--model "$m" "$r/$m.pt");done
for stage in freeze score; do
 for e in moving-pictures scarlet-letter; do
  b=$e
  if [[ $e == scarlet-letter ]];then b=$e-v2;fi
  src=local/cori-speech/catalog-92/sources/$b
  flags=(--edition "$e" --protocol "experiments/protocols/$e-voiced-excitation.json")
  if [[ $stage == freeze ]];then
   python -m experiments.evaluation.willows_panel "$src/book.txt" "$r/$e-frozen" "${flags[@]}" --vocoder checkpoint "${opts[@]}"
  else
   mkdir -p "$r/$e-scored/isolated-words"
   if [[ -d local/restored-turns/$e-scored/isolated-words ]]; then cp local/restored-turns/$e-scored/isolated-words/*.json "$r/$e-scored/isolated-words/"; fi
   python -u -m experiments.evaluation.willows_score "$src" "$r/$e-frozen" "$r/$e-scored" "${flags[@]}" --whisper-model local/whisper-align/small-en --harmonics --accents --mel-breakdown >"$r/$e.log" 2>&1
  fi
 done
done
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.excitation_strength "$r" --seed 1642
python -m experiments.evaluation.control_colour "$r/controls"
```
