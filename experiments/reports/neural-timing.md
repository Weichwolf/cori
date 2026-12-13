# Neural timing and pitch diagnostics

Read [control lab](../../docs/control-lab.md) for the environment, corpus split and model
rebuild. This development comparison uses all 32 chapter-six texts. Freeze
all variants before opening the target files for a comparison. Never use the
reference timings as inputs to the TTS model. No regression chapter was opened.

## Where is the pitch range lost?

On the contour model the pitch head spans 556 cents between the 10th and
90th percentiles versus 566 cents measured on the generated waveform at the
same voiced times. Median within-passage correlation is 0.977 and median
absolute difference is 23 cents. These frames cover 53% of elapsed time.
Each passage contributes one summary to the median. This measures transfer
inside the model. The error relative to the human performance is much larger.
Prioritize predicting the contour from text.

## GPU comparisons

Start from the contour checkpoint. Continue for 2,400 steps with seed 322,
a fresh optimizer and identical batches. The plain continuation has no extra
loss. The stress variant uses a zero-initialized extension to the first
projection, adding syllable and phone position plus unambiguous dictionary
stress. The interval variant adds an L1 penalty for errors in voiced pitch
changes at distances of 4, 12, 32 and 64 mel frames.

| Continuation | Log-mel dB | F0 cents | Word duration ms | Word melody correlation |
| --- | ---: | ---: | ---: | ---: |
| Plain | 5.62 | 110.31 | 30 | 0.722 |
| Stress | 5.54 | 111.73 | 30 | 0.720 |
| Interval | 5.58 | 111.73 | 30 | 0.723 |

The differences are small. Stress sounded much like plain on the phone and
meeting prompts. All three narrowed the overall pitch range to 547–551 cents
from 572. Retain the earlier acoustic checkpoint. The interval variant was
aligned in a separate batch. MFA adaptation can shift results slightly.

```sh
w=local/cori-speech
for run in plain stress intervals; do
  set --
  case "$run" in
    stress) set -- --stress "$w/hard20/stress.dict" ;;
    intervals) set -- --intervals ;;
  esac
  python -m training.fit.reading_net "$w" "$w/$run" --seed 322 --steps 2400 --pitch-bins --arch attention --contour --warm "$w/contour/attention.pt" "$@"
  python -m experiments.evaluation.reading_trials "$w/$run/attention.pt" "$w/test-$run"
done
```

## Printed pauses

A duration head trained on existing silence phones cannot learn from a comma
that Cori read straight through. Fit a secondary network on all 18,405
aligned punctuation boundaries, including zero-length gaps, with the same
four validation tracks held out. A 64-unit hidden layer predicts a distribution
on 33 bins spaced 50 ms apart. The objective combines squared CDF distance
and cross entropy. Interpolate its median and round to the vocoder clock.
Keep the phrase model and vocoder fixed. The clause inputs are words, lexical
classes, lengths and adjacent punctuation. No alignment is needed in playback.

On 404 validation commas, MAE was 108.6 and 108.0 ms for seeds 320 and 321,
versus 144.9 ms for the training median. On 109 full stops the second seed
achieved 343.9 versus 344.6 ms. Selecting all marks lengthened several
sentence breaks to 1.35 seconds. The two seeds reduced the number of new gaps
above 35 ms from five to three, and the mean absolute gap error from 19.25 to
17.41 and 17.19 ms across 827 boundaries. The 95% paired bootstrap intervals
for the changes were [−4.01, 0.14] and [−4.30, −0.06] ms. Most boundaries
have no pause. The gain is modest and the sample small. Keep the extra model
restricted to commas. For the all-mark ablation pass --marks ',;:.!?'.

```sh
python -m training.fit.reading_gaps "$w/four-books" "$w/contour/attention.pt" "$w/gap-comma" --seed 321
python -m experiments.evaluation.modern_readings "$w/new-comma" attention --models "$w/gap-comma"
python -m experiments.evaluation.reading_trials "$w/gap-comma/attention.pt" "$w/test-gap-comma"
python -m experiments.evaluation.reading_alignment "$w/words4" "$MFA_ROOT_DIR/pretrained_models" "$w/test-contour" "$w/test-gap-comma"
```

Run with the UK MFA installation on PATH. Supply the contour renders from
the control lab. The alignment tool upsamples the neural audio to the
historical 44.1 kHz comparison rate, aligns all variants together, rejects
unknown phones and generates level-matched pairs. Read aggregate.json and
paired-gaps.json under the output's audit/result directory. Bootstrap 10,000
draws of whole passages against the first supplied render, seed 320.

## Selection

| Same alignment, 859 words | Contour | Comma model |
| --- | ---: | ---: |
| Median spectral distance in dB | 5.61 | 5.59 |
| Median absolute voiced F0 error in cents | 110.31 | 109.67 |
| Voiced coverage | 86.75% | 86.53% |
| Median absolute word duration error in ms | 30 | 30 |
| Mean absolute gap error in ms | 19.17 | 16.82 |
| Gaps extended by over 35 ms | 32 | 22 |
| New gaps over 35 ms | 5 | 3 |
| Gaps shortened by over 35 ms | 65 | 70 |

The paired 95% interval for the gap MAE change was −4.21 to −0.69 ms.
Promote the comma model. The main improvement is pause timing. The spectral
and pitch differences are small and both metrics remain outside the goals.
The separate continuation experiments do not justify more GPU time on
their current objectives.

In 0062 “and, bounding with joy” flows more smoothly. The breath still
sounds hissy. In 0036 the pause before “though” disappeared. In 0046 the
pause before “Amadis” fell from 390 to 90 ms against 290 ms in the original.
The modern microphone sentence has a less hesitant transition, although
contrastive emphasis still needs work. The model cannot infer a missing
breath where there is no punctuation. A preliminary replay of the historical
break classifier with validation chapters excluded predicted only one
chapter-six break above 0.65 and did not reliably locate the missing breaths.
No such classifier is enabled.
