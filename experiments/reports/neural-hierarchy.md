# Does a sentence network need to hear its own prediction?

The [word prosody study](neural-oracle.md) found substantial room to improve
word pitch with the existing decoder. Here we ask two separate questions.
Does seeing the predicted acoustic contour help the text network correct
it? Does it help to split the correction into a shared register per clause,
a centred accent per word and a signed slope across the two voiced halves?

## Design

All four variants start with the same two-layer, width-128 Transformer
backbone, frozen contextual text vectors and predicted durations. The
hierarchical head averages register logits and subtracts the mean accent
within each punctuation-bounded clause, ignoring padding. It adds the word
accent and applies opposite slope offsets before the usual tanh limit
of about 173 cents per half. A single-word clause has zero accent by design.
Conditioning adds a learned projection of two predicted log pitches and
two support flags. The extra acoustic pass stops before mel decoding.
It never reads target audio. Playback uses the current text clock and
retains the existing cadence correction.

Train on 9,559 inventory sequences and select on 311 development sequences
(151,735 words combined). The cached predictions come from the earlier
punctS reader without prominence, so the training clock can differ from
Inverted playback. Use AdamW, the existing smooth L1 and sentence spread
loss (weight 1.6), and seeds 591 through 594. Select a common checkpoint
per variant at epochs 0, 1, 2, 4, 8 or 12 by mean absolute error plus
0.6 times spread error averaged over seeds. Then average predictions.

## Development results

The first column of numbers shows mean single-model validation error across
epochs. Remaining measurements are for four-model ensembles. Pitch, spread
and spread error are in cents. The original average spread was 251.18.

| Head | MAE at 0 / 1 / 2 / 4 / 8 / 12 | Epoch | MAE | Spread | Spread error | Peak word hit % |
|---|---|---:|---:|---:|---:|---:|
| Inverted | existing | — | 162.39 | 211.03 | 63.46 | 34.38 |
| Flat | 164.0 / 164.8 / 163.2 / 163.5 / 164.1 / 165.2 | 2 | 162.09 | 209.06 | 64.06 | 34.38 |
| Flat + base | 164.0 / 164.0 / 162.4 / 161.8 / 162.2 / 162.3 | 8 | 160.83 | 213.07 | 61.31 | 35.07 |
| Hierarchy | 164.0 / 164.5 / 162.5 / 162.0 / 163.0 / 165.0 | 4 | 160.88 | 209.74 | 63.67 | 36.11 |
| Hierarchy + base | 164.0 / 164.3 / 162.2 / 160.8 / 160.0 / 160.9 | 8 | 159.08 | 208.02 | 63.85 | 33.68 |

The combined head reduced average error while missing more peak words.
The flat conditioned head best preserved the range. A 12-epoch fit took
6.4–7.4 seconds on the RTX 3060 excluding feature extraction. Peak allocated
memory reached 1,563 MiB including cached tensors. The repeat process
overlapped the end of the first sweep, so times are approximate.

Repeating both conditioned variants from a new process reproduced all
eight selected weight sets exactly (423,298 parameters per flat head
including its encoder and 423,427 per hierarchical one).

## Frozen waveform measurements

Freeze all five readers from text before opening any reference on the
64-passage development panel. All share a phone clock. At an 85 Hz floor
there were 3,496 common voiced halves. Average errors per passage, giving
each passage equal weight. These are diagnostic means in cents, separate
from the project median frame target. Reference spread was 271.70.

| Reader | Pitch MAE | Spread | Spread error | Word step error | Clause-centred error |
|---|---:|---:|---:|---:|---:|
| Inverted | 161.54 | 215.51 | 65.14 | 156.40 | 114.86 |
| Flat | 161.22 | 213.84 | 65.24 | 155.30 | 115.71 |
| Flat + base | 160.80 | 222.23 | 61.10 | 158.75 | 117.02 |
| Hierarchy | 160.39 | 217.97 | 62.90 | 158.12 | 116.42 |
| Hierarchy + base | 156.19 | 219.34 | 62.44 | 153.25 | 114.08 |

The combined head improved pitch in 46 of 64 passages vs Inverted
(95% paired passage bootstrap interval −8.28 to −2.53 cents) and 43 vs
the retrained flat reader (−8.18 to −2.16). The mean advantage over
Inverted was 5.07 cents at 70 Hz and 4.51 at 110 Hz. These intervals
do not account for repeated development comparisons or chapter effects.

## Listening

I listened to 12 new, corpus-checked texts per comparison, with random
order and matched active levels. In prompt order a through l I preferred
positions `2-1-211-221-` for the combined head comparison and
`12-12-21212-` for flat + base (dash means tie). Decoding the keys
gave the combined head four wins, four losses and four ties. Flat + base
had five wins, four losses and three ties. Many choices were marginal.
The robot question and the kettle question lacked a convincing change
of attitude. Both readings of the phone and midnight examples paused
rather mechanically between sentences. I heard no obvious clicks or loops.
This was one listener with repeated texts.

I also compared level-matched original, Inverted and combined readings.

- On 211-0029-0, the largest gain, pitch error fell from 255 to 214 cents.
  The original lifts into “Come into the house” and drops into a quieter
  narrator voice. The candidate still blends the two roles and has an
  audible puff before “I said”. The excerpt begins mid-thought.
- On 326-0001-897, the largest regression, error rose from 143 to 170.
  Both renders take 5.11 seconds against 4.41. The recording runs through
  “coming in search of us” lightly. The synthetic syllables feel weighted
  individually and the breath at the comma stands out.
- On 110-0020-8, the highest remaining error (304 cents), the original
  changes register and accelerates towards “so much more artistic”.
  Both synthetic voices have a recognisable vowel colour but sound thinner,
  with regular pauses and little of the original irony or dynamic range.

CPU-only CLI rendering of the robot question worked twice with identical
PCM. The text was clear and the ending sounded rather flat.

## Replication and decision

Freeze Inverted and the combined candidate on the other 109 development
passages with no further fitting. These come from the same development
chapters and are separate from the locked evaluation. The apparent benefit
disappeared. At 85 Hz, 5,450 common halves gave 167.31 vs 168.36 cents
(53 wins, paired interval −2.14 to +4.40). At 70 Hz the change was −0.90
and at 110 Hz +0.11. Word step error rose from 162.53 to 164.43 at 85 Hz.

On 211-0029-686 I heard the original pause and inhale before stressing
“locked”. Both synthetic readings hurry across the join. The 74 cent
regression sounds less dramatic than the number suggests. On 110-0011-12,
the worst combined error at 352 cents, the original bounces up on “tooth”,
“vanity” and “digestion” then changes pace. Both readers flatten the list.

Keep Inverted as the CLI default. Retain the combined checkpoint for
comparisons. Test joint prediction of timing, energy and pitch on complete
sentences before allocating longer runs. A pitch-only change cannot move
a pause or restore a missing acceleration.

## Rebuild

Follow the [lab setup](../../docs/control-lab.md) through Inverted. Use fresh folders.

```bash
p=local/hierarchy
w=local/cori-speech
python -m experiments.neural.hierarchy_trials "$p"
python -m experiments.neural.hierarchy_trials "$p/repeat" --modes conditioned both --verify "$p"
python -m experiments.neural.cadence_data "$p/valid" --models "$w/inverted" "$p"/{plain,conditioned,hierarchy,both}
python -m experiments.neural.reliable_score "$p/valid" inverted plain conditioned hierarchy both
python -m experiments.neural.cadence_data "$p/confirm" --remainder --models "$w/inverted" "$p/both"
python -m experiments.neural.reliable_score "$p/confirm" inverted both --remainder
for m in "$w/inverted" "$p"/{both,conditioned}; do
  python -m experiments.evaluation.modern_readings "$p/early/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-hierarchy.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/early/"{inverted,both}/attention "$p/blind-both" --seed 17580277567084323581
python -m experiments.evaluation.listening_pairs "$p/early/"{inverted,conditioned}/attention "$p/blind-conditioned" --seed 13383820523685441559
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'Did the robot really ask for a day off?' --models "$p/both" -o "$p/cpu.wav"
```
