# Vowel dynamics and residual flow matching

Keep [Sentence Mark](neural-punctuation.md) as the default. Motion improved
spectral agreement slightly without a convincing listening win. A larger
flow model sounded promising on short prompts but lost pitch control.

## Common setup

Freeze Sentence Mark and the waveform decoder. Use 21,036 intact training
units and 687 validation units from tracks 5, 110, 211 and 326. Cache
predicted spectra on the aligned phone clock. Omit the optional predicted
pitch offset during caching because its frame count depends on predicted
durations. Text playback uses the full predicted timing and pitch path.
Aligned validation is a diagnostic and differs from free reading.
All fits ran on an RTX 3060. Times include quick checks and exclude data
preparation and full scoring. Some fits overlapped with other GPU work.

## Smooth spectral gains

Predict eight gains per frame with one 64-unit SiLU hidden layer and
linearly interpolate across 80 bands. Start at identity, limit the gains to
±0.8 natural log units and fade out in silence. Smooth uses only the predicted
spectrum (5,704 parameters). Stress adds 12 stress indicators and two phone
clocks (6,600). Motion also penalizes errors in low/mid log energy changes
over four and eight frames when either endpoint is a vowel. Pool squared
amplitudes in the first 40 mel bands. Require both frames to be active.
This measures local dynamics, including unstressed vowels.

Backpropagate through the waveform, STFT and mel filters as in
[Colour](neural-colour.md). Use Frame loss plus 1.5 times broad profile
error and twice the contour error for Motion only. All variants use
the broad term. Sample complete units without a length cutoff, targeting
384 frames. Use fused AdamW, cosine decay from .003 to .0001 and gradient
norm limit one. Select every 50 steps by the same cost for all models with
unit contour weight and no correction penalty on ten fixed validation
batches (seed 433). Score all held units in FP32. Training used BF16 for
waveform generation. Fits took 11–26 seconds and peaked at 3,721 MiB.

| Model | Step | Magnitude dB | Broad profile dB | Vowel contour dB |
|---|---:|---:|---:|---:|
| Sentence Mark | 0 | 6.315 | 1.679 | 3.366 |
| Smooth 433 | 50 | 6.323 | 1.437 | 3.360 |
| Smooth 434 | 150 | 6.304 | 1.424 | 3.357 |
| Stress 433 | 50 | 6.330 | 1.454 | 3.351 |
| Stress 434 | 150 | 6.310 | 1.421 | 3.361 |
| Motion 433 | 150 | 6.303 | 1.456 | 3.303 |
| Motion 434 | 100 | 6.293 | 1.430 | 3.288 |

Quick contour errors at steps 50, 100 and 150 were 3.360, 3.399,
3.386 for Motion 433 and 3.397, 3.355, 3.368 for 434. Absolute level
offset worsened from 1.420 to 1.506 and 1.576 dB on full validation.

## Conditional flow matching

Learn the distribution of the difference between predicted and recorded
log spectra. Draw a Gaussian source and interpolate to the residual at a
uniform random time per unit. Predict the velocity with squared error on
active frames. Provide the base spectrum and time with sine and cosine.
Use six gated convolution blocks at dilations 1, 2, 4, 8, 2, 1. Use 3,072
frames per nominal batch, BF16, AdamW, gradient norm limit one and cosine
decay from .001 to .00005 over 1,500 steps. Sample with eight Euler steps
from a fixed noise draw (seed 435) scaled by temperature. Clip residuals
at ±3 and fade in quiet regions. No waveform gradient in this screen.

Each cell gives aligned absolute log magnitude error and movement error
in natural log units. Movement compares mean absolute changes by band at
lags 1, 4 and 12, equally weighted per unit. Sentence Mark scored .712
and .216. Width 96 adds 422,864 parameters and took 12–13 seconds.
Width 192 adds 1,638,224 and took 20–22 seconds. Peak allocation was
2,165 MiB including input tensors.

| Width | Seed | Zero | Half | Full |
|---|---:|---:|---:|---:|
| 96 | 435 | 1.111 / .215 | .854 / .187 | .861 / .139 |
| 96 | 436 | 1.027 / .236 | .822 / .192 | .858 / .137 |
| 192 | 435 | .899 / .228 | .787 / .209 | .837 / .152 |
| 192 | 436 | .783 / .231 | .761 / .211 | .836 / .150 |

At half temperature, quick magnitude error for 192/436 went from .879
at 50 steps to .840, .795 and .764 at 500, 1,000 and 1,500. Movement
error rose from .153 to .215. More movement accuracy alone can reward
noise. The next flow experiment should explicitly condition on predicted
pitch and check pitch transfer before increasing the training budget.

## Free reading and listening

Freeze 32 chapter-six WAVs per model before reference comparison. All
859 words matched. Two separate alignments gave the same baseline medians
of 5.20 dB, 96.20 cents and 20 ms. Small alignment differences from
earlier reports are expected. All models retained 20 ms median word error.

| Reader | Median mel dB | Pitch cents | Mean paired mel change and 95% passage bootstrap interval |
|---|---:|---:|---:|
| Motion 433 | 5.11 | 96.74 | −.073 [−.125, −.019] |
| Motion 434 | 5.14 | 96.20 | −.030 [−.069, .011] |
| Flow 192/435 half | 5.45 | 150.64 | +.214 [.144, .279] |

Motion 433 improved median mel on 22/32 passages and active power profile
on 30/32. Flow increased pitch error on 31/32. Median pitch transfer error
between the predictor and rendered audio was 116 cents for Flow versus
15–16 for Motion. These are development passages. Independent tests stay sealed.

I compared level-matched, randomly ordered pairs on ten new prompts.
Counts are personal judgments with repeated prompts and considerable
uncertainty. The three full-temperature checks used only phone, night and door.

| Candidate | Preferred / tied / parent preferred | Pair seed |
|---|---|---:|
| Motion 433 | 4 / 3 / 3 | 5644264471400978314 |
| Motion 434 | 4 / 3 / 3 | 12004985828786861294 |
| Flow 96/435 half | 1 / 0 / 9 | 1784888649991621823 |
| Flow 192/435 half | 6 / 0 / 4 | 15182533902448833139 |
| Flow 192/436 half | 6 / 0 / 4 | 8259811477328492173 |
| Flow 192/435 full | 1 / 0 / 2 | 16857848669081876150 |

Motion gave a little more body to some vowels but the winners changed
between seeds. The contrast between green and grey still sounds subdued.
The smaller flow voice sometimes wobbled on sustained vowels. The wider
model made “early flight” and “blue light” more animated, yet sounded
unstable on “leave” and “drive” in the repeat.

In original-first triples, both Motion and the parent rush “domestic
circle” in 0053, the worst paired mel regression for both seeds.
Even in 0055, the largest mel win for 433, the original has much clearer
changes of emphasis around “misfortune” and “gloomy”. In 0091 the breath
and pause are plausible but “kite” lacks Cori's lift. In 0064 both lack
the original's shift into dialogue. Flow makes “Cornelius” uneven, blurs
the list in 0046 and changes register abruptly around “strict secrecy”
in 0073, its worst pitch regression. No obvious loops or clicks in these
listens. The synthetic readings remain distinguishable.

## Replay

After the [parent build](../../docs/control-lab.md), run from the repository root
with the neural environment and MFA configured. Use fresh output paths.

```sh
w=local/cori-speech
python -u experiments/neural/dynamics_trials.py "$w/vigor"
python -u experiments/neural/flow_trials.py "$w/vigor-flow"
prompts=experiments/protocols/modern-dynamics.json
python -m experiments.evaluation.modern_readings local/vigor-new/base attention --models "$w/punctS/selected" --prompts "$prompts"
for n in motion433 motion434 flow192s435t5 flow192s436t5 flow96s435t5 flow192s435t10
do
  root="$w/vigor"
  case "$n" in flow*) root="$w/vigor-flow" ;; esac
  python -m experiments.evaluation.modern_readings "local/vigor-new/$n" attention --models "$root/$n" --prompts "$prompts"
  python -m experiments.evaluation.listening_pairs local/vigor-new/base/attention "local/vigor-new/$n/attention" "local/prom-blind-$n"
  case "$n" in motion*|flow192s435t5) python -m experiments.evaluation.reading_trials "$root/$n/attention.pt" "$w/test-$n" ;; esac
done
python -m experiments.evaluation.reading_trials "$w/punctS/selected/attention.pt" "$w/test-punctfinal"
python -m experiments.neural.colour_playback local/vigor-book "$w/test-punctfinal" "$w/test-motion433" --seed 2754819144308846951
python -m experiments.neural.colour_playback local/vigor-flowbook "$w/test-punctfinal" "$w/test-flow192s435t5" --seed 13047380020253770181
python -m experiments.evaluation.reading_alignment "$w/vigor-read" "$MFA_ROOT_DIR/pretrained_models" "$w/test-punctfinal" "$w/test-motion433" "$w/test-motion434"
python -m experiments.evaluation.reading_alignment "$w/vigor-fread" "$MFA_ROOT_DIR/pretrained_models" "$w/test-punctfinal" "$w/test-flow192s435t5"
for run in vigor-read vigor-fread
do
  python -m experiments.evaluation.paired_readings "$w/$run" test-punctfinal
done
```

Pass the listed pair seed with --seed to reproduce a particular order.
