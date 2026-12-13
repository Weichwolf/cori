# Several pitch trajectories per sentence

Keep Inverted. The six-component model assigns more probability to
held speech and its weighted mean is promising in listening. Gains in
absolute pitch error shrink on the remaining passages and with new
seeds. Selecting the most probable component can sound exaggerated.

## Scope and training

Use the [hierarchy study](neural-hierarchy.md) inventory cache, with the
punctS predicted clock before prominence. Join uninterrupted clauses
through sentence punctuation, retaining intact clauses at recording
edges. Use the predicted duration, two predicted pitch halves, their
support flags, word features and frozen contextual embeddings. Withhold
tracks 5, 110, 211 and 326 (311 sequences). Set aside 960 of 9,559
training sequences by a seeded permutation (640). This inner split
can share chapters and clips. Learn on 8,599 sequences, selecting
checkpoints by mean inner negative log likelihood across seeds.

The encoder is a two-layer width-128 Transformer with a convolutional
input. Each component predicts one logit pooled over real words, two
bounded pitch shifts per word and two positive standard deviations.
Each shift unit is 0.5 on the 5 log(F0 / 194 Hz) scale, about 173 cents.
Sum Gaussian log densities over all supported halves **before** mixing
with sentence priors. Require two voiced frames per half on both clocks.
Mask padding. The conditional independence assumption within each
component is a limitation. Each sequence has only one observed reading.

Use AdamW at 0.0008 with gradient norm limit one, length buckets of eight
words, batches up to 192, four seeds 641–644 per setting. Range adds
smooth L1 and 1.6 times the absolute error in within-sentence pitch
standard deviation to the density loss on the weighted mean.
Repeat both Range fits with seeds 645–648. The 28 GPU fits took
6.34–11.82 seconds each on the RTX 3060, excluding feature preparation,
with up to 1,375 MiB peak allocated. Rendering overlapped some fits.
A replay with development targets zeroed on the GPU reproduced all
four selected Range six weight sets exactly (1,378 MiB peak).
Update budgets were matched. The extra loss increased time per update.

| Head | Parameters | Inner NLL × 1000 at epochs 0 / 1 / 2 / 4 / 8 / 12 | Selected | Development NLL | Diversity in cents |
|---|---:|---|---:|---:|---:|
| One | 423685 | 1935 / 1601 / 1570 / 1563 / 1559 / 1561 | 8 | 1.674 | 0 |
| Three | 424975 | 1871 / 1489 / 1471 / 1448 / 1431 / 1426 | 12 | 1.534 | 69 |
| Six | 426910 | 1851 / 1453 / 1431 / 1402 / 1381 / 1377 | 12 | 1.495 | 79 |
| Range one | 423685 | 1935 / 1625 / 1590 / 1580 / 1574 / 1572 | 12 | 1.665 | 0 |
| Range six | 426910 | 1851 / 1471 / 1444 / 1416 / 1395 / 1391 | 12 | 1.495 | 88 |

NLL is in nats per valid half averaged across individual fits. Diversity
is the mean prior-weighted standard deviation of component means.
The highest prior for Range six averaged 34%. Choose the highest prior,
second highest or expectation independently within each seed, then
average across four seeds. Playback is deterministic. The decoder
receives the existing interpolated pitch corrections with unchanged
duration, cadence and air models.

## Rendered transfer

Freeze all controls, gains and WAVs from text per panel before reference
scoring. Use the same 64 passages in both modes, with 3,487 common
voiced halves offline and 3,486 streamed at an 85 Hz pitch floor.
Average per passage in cents. Spread is within-passage standard deviation.
Reference spread was 272. These measures differ from median frame error.

| Playback choice | Full MAE | Spread | Spread error | Stream MAE | Spread | Spread error |
|---|---:|---:|---:|---:|---:|---:|
| Inverted | 161.77 | 216 | 65.21 | 163.73 | 233 | 60.29 |
| One | 159.02 | 178 | 96.15 | 158.19 | 189 | 89.73 |
| Three top | 161.55 | 180 | 93.55 | 161.32 | 192 | 84.02 |
| Six top | 161.63 | 178 | 94.67 | 161.26 | 189 | 87.65 |
| Six mean | 159.13 | 182 | 93.16 | 157.84 | 194 | 84.32 |
| Six second | 163.73 | 183 | 90.83 | 161.99 | 192 | 87.40 |
| Range one | 156.15 | 209 | 68.16 | 159.39 | 223 | 65.40 |
| Range six mean | 156.46 | 221 | 59.31 | 158.33 | 232 | 60.02 |
| Range six top | 168.97 | 260 | 51.93 | 172.39 | 272 | 55.49 |

Switching Six from first to second moves the controls by 46 cents on
active frames and recorded output by 52 cents on common voiced halves.
12% of the halves change by over a semitone (11% streamed). Range six
top versus mean changes the rendered pitch by 55 cents (57 streamed).
Range six mean reduces error against Inverted on 41 of 64 passages
(95% paired bootstrap interval −8.30 to −2.36 cents) and 40 streamed
(−8.35 to −2.59). Clause-centred error barely moves offline, 115.18
to 115.51 cents. The repeated comparisons limit statistical inference.

On the remaining 109 development passages with 5,433 shared halves,
Inverted, Range one, Range six mean and the second four-seed Range six
mean yield 166.95, 166.47, 165.50 and 166.71 cents. The first mixture
improves 59 passages (interval −4.02 to +0.99), the repeat 55 (−2.94
to +2.55). Spread errors are 65.91, 70.06, 64.48 and 67.51. At 70
and 110 Hz floors the mixture gains 3.21 and 3.04 cents against Inverted.

Against Range one the mean mixture improves spread error on 51/64
full, 43/64 streamed and 79/109 remaining passages. The last interval
is −8.90 to −2.31 cents for spread error and −3.63 to +1.57 for pitch
MAE. This is the clearest repeatable advantage of the mixture.

## Listening

I made the following choices before opening the respective randomized
keys. Each pair is matched by active level. The first five rows compare
against Inverted. The last two use a fresh third set of longer prompts.
All three sets passed the inventory overlap check. Results are from
one listener, often slight preferences on repeated prompts.

| Candidate | Set | Positions a–l | Wins / losses / ties |
|---|---|---|---|
| Six top | Full | 21-1112221-2 | 4 / 6 / 2 |
| Range six mean | Full | 2121-212122- | 7 / 3 / 2 |
| Range six mean | Stream | 12122-11122- | 8 / 2 / 2 |
| Range six top | Full | 122112212121 | 4 / 8 / 0 |
| Range six top | Stream | 1122211221-2 | 4 / 7 / 1 |
| Range six mean vs Inverted | Follow-up | 1-2112112121 | 7 / 4 / 1 |
| Range six mean vs Range one | Follow-up | 2-1112211221 | 4 / 7 / 1 |

I liked the question about six coffees, the contrast on “our cat” and
the interrupted telephone question with Range six mean. Top sometimes
sounded too high and tense. Both readers struggle with irony in “Oh,
brilliant” and “I whispered” still sounds spoken aloud. In CPU WAV and
stream playback the Thursday correction was clear, with a longer gap
in the stream. No obvious clicks or loops in these samples.

In level-matched original, Inverted and Range six mean comparisons I
heard the following differences at the extremes of the MAE changes.

- 211-0029-0 improves by 40 cents. “Come into the house” gains a
  little lift, but the original has a livelier change into “I said”.
- 110-0020-8 loses 24 cents. The original holds back on “sometimes”
  and leans into “artistic”. Both synthetic readings lose the smile
  and the variation in breath strength. The British vowels sound
  familiar, though the voice remains thinner than Cori's recording.
- 110-0032-579 gains 49 cents in the follow-up. The opening “Lo”
  feels closer. Both readings leave the pause short.
- 211-0064-10 loses 28 cents. Both rush through the opening list and
  miss the separation and weight of Cori's “here and there”.

The follow-up also exposed “view” sounding like “voo”. UK alignment
normalization strips the palatalization marker from v and f. After
scoring I compared explicit /j/ insertion on “view”, “reviewed the
interview”, “a few viewers” and “few of us”. The standalone words
improved clearly. The longer examples changed less. I enabled this
repair for matching entries in the view, review, interview and few
families and checked CPU CLI playback. Existing explicit pronunciation
choices take precedence. Scores and preferences above predate this
repair. Replays with the new dictionary handling may differ.

Next test a joint distribution of pitch and speaking time on the full
inventory. Compare rounded word clocks, pitch spread and listening
against these matched single-output and mixture readers. The list
example illustrates how a pitch model alone leaves phrasing errors.

## Rebuild

Follow the [lab setup](../../docs/control-lab.md) through Inverted and punctS.
Use a fresh directory. The fit creates peak-data.pt if missing. The
audit uses existing cached clock summaries. The seed comparison uses
a local symlink so that model names are distinct on the playback panel.

```bash
p=local/mixture
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.mixture_trials "$p/fit"
python -m experiments.neural.mixture_trials "$p/range" --spread 1.6 --sizes 1 6
python -m experiments.neural.mixture_trials "$p/seeds" --spread 1.6 --sizes 1 6 --seeds 645 646 647 648
ln -s seeds/range-k6-mean "$p/repeat"
models=("$w/inverted" "$p/fit"/{k1-top,k3-top,k6-top,k6-mean,k6-second} "$p/range"/{range-k1-top,range-k6-mean,range-k6-top})
python -m experiments.neural.cadence_data "$p/full" --models "${models[@]}"
python -m experiments.neural.cadence_data "$p/stream" --stream --models "${models[@]}"
python -m experiments.neural.cadence_data "$p/confirm" --remainder --models "$w/inverted" "$p/range"/{range-k1-top,range-k6-mean} "$p/repeat"
for i in full stream; do
  python -m experiments.neural.reliable_score "$p/$i" "${models[@]##*/}"
  python -m experiments.neural.mixture_audit --audio "$p/$i"
  python -m experiments.neural.mixture_audit --audio "$p/$i" --pair range-k6-top range-k6-mean
done
python -m experiments.neural.reliable_score "$p/confirm" inverted range-k1-top range-k6-mean repeat --remainder
python -m experiments.neural.mixture_audit "$p/fit"/k{1,3,6}-top "$p/range"/range-k{1,6}-top
for i in new live follow; do
  opts=()
  case "$i" in
    new) prompt=modern-mixture; models=("$p/fit/k6-top" "$p/range/range-k6-top") ;;
    live) prompt=modern-mixture-stream; models=("$p/range/range-k6-top"); opts=(--stream) ;;
    follow) prompt=modern-mixture-confirm; models=("$p/range/range-k1-top") ;;
  esac
  for m in "$w/inverted" "$p/range/range-k6-mean" "${models[@]}"; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r set a b seed; do
  python -m experiments.evaluation.listening_pairs "$p/$set/$a/attention" "$p/$set/$b/attention" "$p/ab-$set-$a-$b" --seed "$seed"
done <<'PAIRS'
new inverted k6-top 9657926811163095300
new inverted range-k6-mean 7738136881610179623
live inverted range-k6-mean 13226668547514795019
new inverted range-k6-top 10042854474148481571
live inverted range-k6-top 10272463048783476
follow inverted range-k6-mean 923791161272400850
follow range-k1-top range-k6-mean 7235074505825129984
PAIRS
t='“I said Thursday, not Tuesday.” The woman at the desk sighed.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/range/range-k6-mean" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/range/range-k6-mean" -o "$p/cpu-stream.wav"
```
