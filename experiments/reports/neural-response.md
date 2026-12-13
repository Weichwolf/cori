# How much pitch movement survives the neural decoder?

Keep Inverted. Slow pitch changes transfer well. The main shortfall in
variation already appears in the text prediction. Neither a final pitch
adjustment trained on the controls nor one fitted through an approximation
of the audio response consistently improved the listening results.

## Inventory experiment

Use the [cadence panel](neural-cadence.md) of 384 training passages.
Reserve 62 for inner selection by the first SHA256 byte of clip ID below
51. The parent has seen this inventory. Generate fixed-clock baseline
speech and offsets of ±100 cents just before mel conditioning. Measure
Praat F0 at each frame centre on the final signal including breaths and
gain. On inner passages also render +50 cents as an interpolation check.

To estimate the pitch in a mel spectrum independently of HiFi-GAN, train
two regressors on natural spectra from the 322 fit passages. Predict
pitch from three adjacent frames with SiLU layers of 192 and 96 units.
Use 129,545 voiced frames, seeds 571 and 572, AdamW at .002 and batches
of 1,024. Inner natural frame MAE at 100/400/800/1600 steps was
58/40/35/33 and 58/40/36/32 cents on 25,359 frames. Median final errors
were 13.5 and 12.9 cents. Average the two predictions. This is an estimate
subject to bias on synthetic spectra.

Match voiced ranks within each word to compare the original on the same
predicted clock. Measure cents on voiced speech frames common to all
three primary offsets and the reference. For the percentile range use
the unshifted intersection alone. Aggregate over 62 inner passages.

| Measure | Original | Predicted | Mel estimate | Audio |
|---|---:|---:|---:|---:|
| Mean passage standard deviation | 269.6 | 225.2 | 224.5 | 234.8 |
| Median passage P90 minus P10 | 630.6 | 605.6 | 604.5 | 607.2 |
| Mean of median static half differences | — | 100 | 99.8 | 98.7 |
| 1 Hz amplitude | — | 100 | 98.8 | 98.3 |
| 4 Hz amplitude | — | 100 | 88.7 | 93.4 |
| 8 Hz amplitude | — | 100 | 65.3 | 74.7 |

For the last three rows, render opposing sinusoids of amplitude 100 cents
on identical clocks. Fit sine, cosine and intercept to half the difference
on shared voiced frames. Report median fitted amplitude. Mel measurement
itself uses three frames and can attenuate rapid changes. The estimates
cannot separate that effect from the mel decoder. Median absolute error
against audio averaged 18.7 cents for mel and 20.1 for predicted pitch.
The [tracker sensitivity](neural-parallel.md) also limits interpretation
of tails and spread.

## Training and validation

Use the local derivative of final log pitch from the ±100 cent readings,
clipped to 0–1.5. The differentiable audio estimate adds the product of
that derivative and the proposed shift to measured baseline pitch. On
23,327 shared inner frames, a +50 cent intervention produced a median
+48.3 cents. Median prediction error improved from 14.38 to 13.96 cents
versus assuming unit slope. Mean error changed from 26.10 to 26.07.
The estimate ignores temporal interactions.

Learn a correction bounded at 100 cents from predicted pitch, voicing
and [four movement bands](neural-contour.md). Direct optimizes control
pitch and Audio optimizes the local estimate. Minimize smooth L1 with
beta 60 cents plus .8 times mean absolute passage spread error. Fit
120,420 frames with full-batch AdamW at .014. Use seeds 573–576 and
average outputs at playback. Zero output initialization makes the four
linear fits equivalent. Four GPU fits took 1.2–1.9 seconds per condition,
up to 48 MiB allocated for fitting. Selection uses estimated audio MAE
plus .8 times spread error over 23,409 inner frames.

| Model | Score at 0 / 5 / 15 / 40 / 100 / 200 steps | Step | Real WAV MAE at 70 / 85 / 110 Hz floors | Spread at 85 |
|---|---|---:|---|---:|
| Inverted | 211.26 | 0 | 161.40 / 161.87 / 151.37 | 216.84 |
| Direct linear | 211.26 / 211.24 / 211.79 / 211.27 / 211.18 / 211.20 | 100 | 162.59 / 162.33 / 151.82 | 222.31 |
| Audio linear | 211.26 / 211.12 / 210.97 / 211.06 / 211.06 / 211.09 | 15 | 161.82 / 162.03 / 151.39 | 219.72 |
| Direct 16 | 211.26 / 211.80 / 211.17 / 211.21 / 211.15 / 211.07 | 200 | 163.36 / 163.22 / 152.16 | 222.33 |
| Audio 16 | 211.26 / 211.22 / 210.94 / 211.10 / 211.08 / 211.13 | 15 | 161.82 / 161.61 / 151.37 | 218.52 |

Freeze all 320 validation readings from text before [scoring](neural-reliability.md).
At 85 Hz there were 3,506 shared word halves in 64 passages. Original
mean spread was 271.32 cents. The paired 95% passage bootstrap interval
for Audio 16 minus Inverted pitch error was −1.13 to +0.60 cents.

I heard all 12 anonymous level-matched fresh pairs per nonlinear model.
Audio 16 won four with six ties. Direct 16 won four with three ties on
the same prompts. “I'm here” lacked a whisper, and the long pause after
“she called” interrupted the warning. No obvious loops or clicks.
Audio 16 also ran on CPU. On matched originals and both Inverted and
Audio 16, the largest improvement (110-0016-8) still missed the emphasis
on “a woman” versus “a man”. In the largest regression (211-0005-7),
the voice was recognizable but both synthetic versions left a longer
gap after “passed” and less audible breath before “and very far away”.

## Reproduce

Use the [lab setup](../../docs/control-lab.md) through Inverted and fresh directories.

```bash
p=local/response
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.response_data "$p/probes"
python -m experiments.neural.response_mel "$p/mel.pt"
python -m experiments.neural.response_data "$p/sine" --modulation
python -m experiments.neural.response_audit "$p"
python -m experiments.neural.response_trials "$p"
python -m experiments.neural.cadence_data "$p/valid" --models "$w/inverted" "$p"/{direct0,audio0,direct16,audio16}
python -m experiments.neural.reliable_score "$p/valid" inverted direct0 audio0 direct16 audio16
for m in "$w/inverted" "$p/audio16" "$p/direct16"; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-response.json --corpus "$w/dash-joins/four-books/clips.json" --pitch-transfer
done
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,audio16}/attention "$p/ab-audio16" --seed 16578061043939039760
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,direct16}/attention "$p/ab-direct16" --seed 17865087045879197760
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'I said the green one, not the blue one.' --models "$p/audio16" -o "$p/cpu.wav"
```
