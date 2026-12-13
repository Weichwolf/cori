# Sentence context and pitch peaks

## Question

Can a model predict which word Cori will pitch highest? This is one
aspect of prominence. A low accent, a change in duration or a stronger
vowel can also emphasize a word. The highest pitch alone cannot establish
whether a reading conveys the intended meaning.

## Training

Start with [Sentence Mark](neural-punctuation.md), remove the half-word
pitch corrections and regenerate predictions after the pronunciation
updates. Freeze 6,824 inventory and 215 validation passages (4,264,693
frames) before loading any recorded pitch. Retain validation tracks 5,
110, 211 and 326. Use 9,559 training and 311 validation sentence sequences
covering 151,735 words. Boundaries follow sentence punctuation and gaps
in the inventory. Some sequences start or end with a partial sentence.

Use the [Expressive architecture](neural-sentence-pitch.md), its optimizer,
128 hidden channels and two attention blocks. Compare BERT layer eight
with clause context against context up to sentence breaks. Include the
punctuation tokens and retain the representation of each word's first
piece. The reader still sees the same word features and durations.

For each word take the higher of two log-pitch means over voiced halves,
requiring two voiced frames in both the prediction and the recording in
a half. Use only comparable halves. Normalize the peaks over words by
softmax at a temperature of .45 in model units (156 cents). Add the cross
entropy of the predicted distribution against the recorded distribution
to the existing smooth L1 and 1.6 times spread loss. Use at least four
eligible words for ranking. Compare weights 0, .35 and 1. Train four
seeds per condition (437–440). Use the same checkpoint epoch across seeds.
Select by mean half-word MAE plus .6 times spread error, .15 times
shortfall and .25 times height error, all in cents. Shortfall measures
how far the chosen word in the recording falls below the actual peak.
Height compares the predicted and recorded maxima regardless of position.
An exact hit has zero shortfall. Check epochs 0, 1, 2, 4, 8 and 12.
Average the four sets of shifts for playback.

## Validation

Keep Sentence Mark for now. Use 288 eligible sequences for the last
three columns. The other columns use the eligibility rules of Expressive.
Report ensemble results. All errors except hit rate are in cents.
Seeds A are 437–440 and B are 441–444.

| Context | Rank weight | Seeds | Epoch | MAE | Spread error | Shortfall | Height error | Hit % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Current CLI | 0 | 413–416 | 4 | 162.38 | 63.46 | 131.29 | 151.02 | 34.38 |
| Clause | 0 | A | 2 | 161.71 | 65.44 | 129.50 | 153.27 | 34.72 |
| Clause | .35 | A | 0 | 164.01 | 66.42 | 128.88 | 157.09 | 32.64 |
| Joined | 0 | A | 8 | 158.90 | 63.81 | 114.15 | 147.34 | 34.72 |
| Joint | .35 | A | 8 | 160.89 | 63.51 | 112.74 | 154.82 | 38.19 |
| Strong | 1 | A | 12 | 161.98 | 64.54 | 110.69 | 160.21 | 40.28 |
| Joined | 0 | B | 12 | 158.30 | 62.97 | 123.93 | 145.17 | 35.07 |
| Light | .08 | B | 12 | 159.85 | 62.69 | 120.25 | 147.69 | 34.38 |

On the RTX 3060 each of 28 fits took 5.09–6.83 seconds after feature
preparation. Peak allocated memory during fits reached 996 MiB.
At epochs 1, 4, 8 and 12 mean individual MAE for Joined A was 163.31,
161.40, 160.88 and 162.35. Joined B gave 163.16, 161.67, 161.68 and
161.01. Strong gave 163.73, 162.59, 164.09 and 164.29. Joined B still
compressed pitch spread to 209.1 cents versus 251.2 recorded. The
checkpoint criterion favors Joined over Strong in spite of fewer hits.

## Text-only playback

Freeze all 32 chapter-six WAVs per model before reference comparison.
All alignments matched 859 words with 20 ms median absolute word
duration error. The final three columns use whole-word pitch from the
aligned WAVs on common words with two or more voiced comparison frames.
This differs from the two-half training diagnostic. Evaluate 37 sentences
or fragments with at least four comparable words. Strong had a separate
joint alignment. Small differences between parent scores reflect realignment.

| Model | Mel dB | Pitch cents | Hits | Shortfall | Height error |
|---|---:|---:|---:|---:|---:|
| Parent | 5.20 | 95.67 | 14 | 116.1 | 143.4 |
| Joined A | 5.20 | 97.56 | 12 | 125.3 | 146.0 |
| Joint | 5.18 | 98.95 | 12 | 115.3 | 155.5 |
| Joined B | 5.19 | 95.67 | 13 | 123.0 | 140.8 |
| Parent for Strong | 5.18 | 96.20 | 14 | 116.8 | 142.7 |
| Strong | 5.19 | 97.84 | 12 | 158.3 | 158.3 |

Joined B improved pitch medians in 19/32 passages. Mean paired change
was −.034 cents with passage bootstrap 95% interval [−5.36, +5.37].
Mel change was −.015 dB [−.068, +.032]. No clear overall win.
The independent test chapters remain sealed.

I listened to randomly ordered, level-matched pairs against the parent
on [12 new prompts](../protocols/modern-peaks.json). These are repeated
judgments by one listener. The differences were frequently subtle.

| Model | Preferred | Pair seed |
|---|---:|---:|
| Joined A | 6/12 | 5554643591871857815 |
| Joint | 6/12 | 14373844697586920783 |
| Joined B | 7/12 | 16602580780855179880 |
| Strong | 7/12 | 18137518513348154230 |

Joined B helped the contrast on blue/white and the transition after
“quite suddenly”. Both readers still sound restrained on the exclamation
about keys. I heard little reliable distinction on right/wrong.
In original-first triples, Joined B sounds closer on “Henry Clerval”
in 0053 but the preceding words are rushed. In 0028 both readers lack
the original pause after “yourself”. In 0004 both run the opening
clause together. Strong lacks the change in character voice in 0064
and misses the breath at “eyes” in 0080. No clicks or loops stood out.
I checked Joined B on CPU and heard clean separation between the seat
and train prompts in streaming. The next comparison should jointly
model duration and pitch on stressed syllables. Concentrating on one
maximum per sentence misses low accents and multi-word contrasts.

## Replay

After the [lab setup](../../docs/control-lab.md), use fresh directories. The two
training runs shared the same frozen word summaries locally. The commands
below reconstruct them separately.

```bash
w=local/cori-speech
python -m experiments.neural.peak_trials "$w/peaks" --modes clause rank joined joint strong
python -m experiments.neural.peak_trials "$w/peaks2" --modes joined light --seeds 441 442 443 444
for n in base joined joint repeat strong
do
  m="$w/peaks/$n"
  case "$n" in
    base) m="$w/punctS/selected"; dest=test-prospect ;;
    repeat) m="$w/peaks2/joined"; dest=test-peakrepeat ;;
    *) dest=test-peak$n ;;
  esac
  python -m experiments.evaluation.modern_readings "local/peak-new/$n" attention --models "$m" --prompts experiments/protocols/modern-peaks.json --pitch-transfer
  python -m experiments.evaluation.reading_trials "$m/attention.pt" "$w/$dest"
done
python -m experiments.evaluation.reading_alignment "$w/peak-read" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{prospect,peakjoined,peakjoint,peakrepeat}
python -m experiments.evaluation.reading_alignment "$w/peak-sread" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{prospect,peakstrong}
for d in peak-read peak-sread
do
  python -m experiments.neural.peak_scores "$w/$d"
  python -m experiments.evaluation.paired_readings "$w/$d" test-prospect
done
python -m experiments.evaluation.listening_pairs local/peak-new/{base,repeat}/attention local/prom-blind-peakrepeat --seed 16602580780855179880
python -m experiments.neural.colour_playback local/peak-book-repeat "$w"/test-{prospect,peakrepeat} --seed 14434675441213126438
python -m experiments.neural.colour_playback local/peak-book-strong "$w"/test-{prospect,peakstrong} --seed 12909193715293289106
```
