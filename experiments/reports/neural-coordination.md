# Can a shared sentence model coordinate emphasis?

Keep Inverted as the default. The small joint model reduced pitch error
slightly, with no clear listening advantage. Its timing predictions were
too small to change any word on the development panel. Amplifying the
correction did not help on the internal holdout.

## Training

Freeze Inverted controls, relative gains and waveforms from text on 384
multi-clause inventory passages. Measure generated word durations, pitch
over two voiced halves and relative RMS levels against the aligned originals.
Centre level differences by passage median. Split by source clip using
the existing response study hash. Fit on 504 sequences (8,583 words)
and select on 107 sequences (1,684 words). Keep complete sentences or
punctuation-bounded fragments and mask padding and unsupported pitch halves.
The input is lexical context, punctuation, word position and predicted
pause features. No original audio or target timing enters prediction.

The split network uses independent one-layer width-32 Transformers for
timing, pitch and level. Joint uses one width-60 Transformer. Motion adds
half weight on adjacent differences of all four residuals within sentences.
All use bounded outputs, about 0.2 log duration, 173 cents per anchor and
4 dB per word. Fit with AdamW at 0.0015 and smooth L1, batches of 64
sentences. Choose by mean across seeds 601–604 of the sum of errors
relative to step zero, with half weight on each pitch anchor. Average
the four predictions at the chosen step. These are small residual models
on top of a frozen reader.

| Model | Parameters | Steps chosen | Seconds for four fits | Peak MiB | Mean early pitch error at 0 / 5 / 15 / 40 / 100 / 200 steps |
|---|---:|---:|---:|---:|---|
| Split | 33,540 | 40 | 10.26 | 128 | 161 / 160 / 160 / 159 / 162 / 167 |
| Joint | 34,564 | 5 | 4.05 | 105 | 161 / 160 / 160 / 160 / 164 / 172 |
| Motion | 34,564 | 40 | 4.52 | 105 | 161 / 160 / 159 / 159 / 161 / 167 |

RTX 3060 measurements exclude rendering and data preparation. Split ran
first and includes optimiser startup. A fresh process reproduced all twelve
selected sets of weights exactly from the cached training data.

## Text-only playback

Freeze all four readers on 64 development passages before opening the
references. Average absolute errors over 1,869 words, including 1,799
early and 1,688 late common pitch observations. Tempo measures the error
in successive log word duration ratios within sentences (1,766 pairs).
The pause locations are fixed. Retiming happens before cadence and
prominence pitch shifts, and level changes use the smoothed gain envelope.

| Reader | Log duration | Tempo | Early cents | Late cents | Relative dB | Changed word lengths |
|---|---:|---:|---:|---:|---:|---:|
| Inverted | .1333 | .1909 | 166.29 | 159.67 | 1.963 | — |
| Split | .1335 | .1906 | 166.87 | 162.32 | 1.981 | 215 |
| Joint | .1333 | .1909 | 165.56 | 159.10 | 1.974 | 0 |
| Motion | .1339 | .1911 | 169.04 | 163.68 | 1.964 | 326 |

Joint minus Inverted had 95% paired passage bootstrap intervals of
−2.94 to +1.71 cents early and −2.86 to +1.57 late. Before pauses,
late error dropped from 118.53 to 114.27 cents (188 observations,
interval −15.20 to +2.04). None justifies scaling this architecture.

On the internal holdout only, simulate rounding each predicted duration
to whole mel frames, ignoring minimum phone lengths. At gains 0, 0.5,
1, 2, 4 and 8 the joint head changed 0, 0, 2, 89, 407 and 671 words.
Mean absolute duration errors were 28.67, 28.67, 28.67, 28.69, 28.83 and
29.55 ms. The best motion setting (half gain) gained just 0.05 ms.
These are means on training inventory, separate from the project median
target. Next test conditioning on the underlying predicted speech durations
and learning phrase pace separately from word timing on the larger
inventory. Validate after frame rounding.

## Listening

I listened blind to active-level matched pairs on twelve new texts checked
against the corpus. In a–l order my preferences were `1-2-122-1-21`
for Joint (four wins, four losses, four ties) and `2211-2121-12` for
Motion (five wins, five losses, two ties). Differences were subtle and
these are single-listener impressions with repeated prompts. The list of
devices had conspicuous breaths, the folder question sounded oddly calm
and “very slowly” lacked a marked change of pace. No clear clicks or loops.
CPU-only WAV export worked. I also listened to the CPU stream of the lift
example. Both sentences were intact, with a long pause between them.

I compared matched originals, Joint and Motion at the largest Joint changes
in passage mean absolute pitch error and the worst remaining passage.

- 110-0016-8 improved from 228 to 211 cents. Both synthetic readings lack
  the original's lift on “always” and “perfectly” and its quickening ending.
- 211-0007-7 regressed from 110 to 135 cents. The British vowels are close,
  but the synthetic delivery hurries through “swaying and writhing”. The
  breath pattern sounds more regular than Cori's.
- 110-0020-8 stayed near 319 cents. The original is brighter, much more
  animated and pointed on “so much more artistic”. Both candidates sound
  restrained and miss the softer ironic finish.

## Rebuild

Use the [lab setup](../../docs/control-lab.md) through Inverted and a fresh directory.

```bash
p=local/coord
w=local/cori-speech
python -m experiments.neural.coordination_trials "$p" --prepare
python -m experiments.neural.coordination_clock "$p" split joint motion
python -m experiments.neural.cadence_data "$p/valid" --models "$w/inverted" "$p"/{split,joint,motion}
python -m experiments.neural.cadence_score "$p/valid" inverted split joint motion --all-words
for m in "$w/inverted" "$p"/{joint,motion}; do
  python -m experiments.evaluation.modern_readings "$p/early/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-coordination.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/early/"{inverted,joint}/attention "$p/blind-joint" --seed 881228092050216933
python -m experiments.evaluation.listening_pairs "$p/early/"{inverted,motion}/attention "$p/blind-motion" --seed 8343601095837951366
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'The quicker I typed, the further behind I fell.' --models "$p/joint" -o "$p/cpu.wav"
printf '%s\n' 'The lift stopped. Somewhere above us a child began to laugh.' | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/motion" >"$p/stream.pcm"
```
