# Sentence rhythm and variation between readings

Keep Inverted. The mixture changes hundreds of word lengths. Those
changes do not reliably improve timing on unseen passages. Range six
mean from the [pitch study](neural-mixture.md) remains the stronger pitch
comparison. None of the joint heads warrants a longer run.

## Inventory and GPU experiment

Rebuild pre-cadence, pre-prominence Inverted predictions using the
corrected dash joins, glides, quotes and paragraph layout. Use the
text-derived word clock and batched predicted pitch and voicing. For
each training shard, freeze the inputs and predictions before extracting
reference targets. Validate chapter identities and check word counts
against all 103 inventory training chapters. Exclude development tracks
5, 110, 211 and 326. The resulting 6,769 passages contain 149,787 words.
Group intact clauses through sentence punctuation within contiguous
passages. Split by source clip using SHA-256 first byte below 51 for
1,926 inner sequences and fit on the other 7,700.

Use the two-layer width-128 conditioned Transformer from the previous
study. Each component predicts means and positive scales for log duration
ratio divided by 0.2 and the two pitch residuals per word in units of
173 cents. Mask padding, missing durations and pitch halves with fewer
than two voiced frames on either clock. Bound means with tanh. Pool two
logits per component across the sequence. Split uses independent mixtures
for time and pitch with a shared encoder. Joint averages the two logits
before softmax and assigns one component to the whole sequence across
both tasks. One has just one component. The six-component models each
have 429,232 parameters, One has 424,072.

Minimize negative log likelihood per observed scalar plus the previous
smooth L1 pitch and 1.6 spread objective. Motion adds half the sum of
smooth L1 on duration error in 40 ms units and absolute log tempo change
error. Round to the nearest frame in the forward pass, with a minimum of
two frames per phone and a continuous derivative. Use the prior-weighted
means, averaged across four seeds before rounding at playback. Preserve
silence phones, distribute each rounded word total across speech phones
and apply cadence to the resulting frame clock.

Use AdamW at 0.0008, gradient norm limit one, batches up to 192 sequences
in eight-word length buckets, seeds 651–654 and repeats 655–658. Select
by mean inner NLL. Every sweep chose epoch 12. Main fits took 7.62–11.17
seconds per seed on the RTX 3060 excluding preparation, up to 1,873 MiB
allocated, overlapping some playback. The table shows individual NLL
averaged across seeds and timing for the ensemble. Tempo is absolute
error in the change in log duration between adjacent words within the
sentence, multiplied by 1,000.

| Head | NLL × 1000 at epochs 0 / 1 / 2 / 4 / 8 / 12 | Word MAE ms | Tempo | Words changed % |
|---|---|---:|---:|---:|
| Unchanged | | 28.068 | 182.47 | 0 |
| One | 1729 / 1500 / 1472 / 1454 / 1454 / 1452 | 28.030 | 182.49 | 21.97 |
| Split | 1676 / 1379 / 1358 / 1340 / 1319 / 1319 | 28.114 | 182.50 | 27.87 |
| Joint | 1678 / 1397 / 1372 / 1354 / 1334 / 1332 | 28.062 | 182.66 | 20.99 |
| Motion | 1678 / 1396 / 1370 / 1354 / 1336 / 1333 | 28.062 | 182.89 | 32.87 |
| Split repeat | 1678 / 1378 / 1357 / 1334 / 1319 / 1315 | 28.042 | 182.87 | 14.75 |
| Joint repeat | 1681 / 1399 / 1371 / 1348 / 1335 / 1329 | 28.033 | 182.64 | 11.92 |

Doubling the corrections increased inner word errors for every head.
Across books the median chapter averages of predicted minus recorded
word length were −5.29, +0.32, −11.78 and +3.86 ms. A further 16 fits
reserved 23 chapters (track modulo five equals two, 1,907 sequences)
from head training. The parent already knows these inventory chapters.
Joint and Motion scored 28.191 and 28.175 ms against 28.248 unchanged.
Rescaling the training targets to the predicted total speaking time per
chapter worsened errors to 28.629 and 28.561 ms on the same raw held
targets. Neither variant improved local tempo. This brings the total
to 40 fits. No chapter identifier enters the reader.

## Playback

Freeze controls, gains and WAVs before scoring each panel. Require
identical ordered phones and unchanged pauses. Measure word and clause
speech durations without silence. Pitch uses the common voiced word
halves from the multi-floor study at 85 Hz, averaged per passage in cents.
Spread is within-passage pitch standard deviation. Original spread was
272 cents on the first 64 passages and 266 on the other 109.

| Panel | Reader | Words changed | Word MAE ms | Clause MAE ms | Tempo | Pitch MAE | Spread |
|---|---|---:|---:|---:|---:|---:|---:|
| Full | Inverted | 0 | 30.43 | 101.10 | 190.86 | 161.79 | 215 |
| Full | Range six mean | 0 | 30.43 | 101.10 | 190.86 | 156.63 | 221 |
| Full | One | 329 | 30.50 | 100.15 | 190.14 | 159.53 | 212 |
| Full | Split | 464 | 30.62 | 100.70 | 190.27 | 159.40 | 219 |
| Full | Joint | 299 | 30.49 | 99.44 | 190.83 | 161.64 | 225 |
| Full | Motion | 524 | 30.47 | 99.86 | 190.36 | 160.71 | 218 |
| Stream | Inverted | 0 | 30.46 | 101.31 | 190.18 | 164.05 | 234 |
| Stream | Range six mean | 0 | 30.46 | 101.31 | 190.18 | 158.66 | 232 |
| Stream | One | 311 | 30.50 | 100.84 | 189.69 | 160.96 | 223 |
| Stream | Split | 461 | 30.61 | 101.95 | 189.67 | 161.19 | 231 |
| Stream | Joint | 297 | 30.52 | 99.78 | 190.20 | 163.83 | 235 |
| Stream | Motion | 497 | 30.39 | 100.27 | 189.87 | 162.28 | 231 |
| Remaining | Inverted | 0 | 33.87 | 121.67 | 206.19 | 166.85 | 222 |
| Remaining | Range six mean | 0 | 33.87 | 121.67 | 206.19 | 165.45 | 224 |
| Remaining | Split | 787 | 34.71 | 126.33 | 206.54 | 168.23 | 225 |
| Remaining | Joint | 519 | 34.34 | 123.70 | 206.72 | 170.29 | 228 |
| Remaining | Motion | 859 | 34.37 | 123.26 | 206.99 | 168.19 | 222 |
| Remaining | Joint repeat | 287 | 33.93 | 120.64 | 206.35 | 168.04 | 220 |

On the 109 passages Joint improves word MAE against Split (paired
passage bootstrap 95% interval −0.56 to −0.18 ms) but loses against
Inverted (+0.27 to +0.69 ms). The repeat interval is −0.06 to +0.18 ms.
For track 5 Joint makes already long words longer (+7.95 to +10.01 ms
signed bias). For 211 it reduces the speed bias (−10.96 to −8.87 ms).
These are reused development panels with chapter effects.

## Word metrics

Use 26 mel bands with frame mean removed and 12 relative positions per
word, as in the [reconstruction study](neural-oracle.md). Measure F0 by
autocorrelation at points voiced in all five signals including Cori.
Durations use the predicted phone clocks and reference alignments.
Values are median / 90th percentile. The first two panels have 1,869
words each and 11,912 / 11,923 shared pitch points respectively.
The remaining panel has 2,905 words and 18,080 common pitch points.

| Panel | Reader | Mel dB | Pitch cents | Duration ms |
|---|---|---:|---:|---:|
| Full | Inverted | 5.427 / 7.266 | 112.95 / 344.14 | 20.68 / 69.52 |
| Full | Range six mean | 5.401 / 7.234 | 106.57 / 333.87 | 20.68 / 69.52 |
| Full | Joint | 5.425 / 7.289 | 109.96 / 336.13 | 20.68 / 69.61 |
| Full | Motion | 5.421 / 7.262 | 111.73 / 337.70 | 20.93 / 69.57 |
| Stream | Inverted | 5.437 / 7.311 | 113.56 / 340.55 | 20.68 / 69.50 |
| Stream | Range six mean | 5.410 / 7.304 | 109.96 / 330.76 | 20.68 / 69.50 |
| Stream | Joint | 5.419 / 7.302 | 113.19 / 334.46 | 20.77 / 69.98 |
| Stream | Motion | 5.426 / 7.293 | 114.19 / 334.46 | 20.77 / 69.32 |
| Remaining | Inverted | 5.428 / 7.518 | 119.44 / 354.55 | 22.38 / 79.41 |
| Remaining | Range six mean | 5.422 / 7.515 | 118.08 / 350.12 | 22.38 / 79.41 |
| Remaining | Joint | 5.427 / 7.455 | 120.83 / 357.70 | 22.79 / 79.57 |
| Remaining | Motion | 5.424 / 7.425 | 120.83 / 358.01 | 22.88 / 79.57 |

## Listening

I heard 72 active-level matched pairs on 24 new prompts checked against
the corpus. Positions were randomized. I recorded choices before reading
each set of keys. These slight preferences by one listener share prompts
and a baseline and do not constitute independent votes.

| Against Inverted | Choices a–l | Wins / losses / ties |
|---|---|---|
| Split | 21211-2112-1 | 4 / 6 / 2 |
| Joint | 1221211-2-12 | 5 / 5 / 2 |
| Motion | 21-2121-2221 | 4 / 6 / 2 |
| Stream Split | 212-21-221-1 | 3 / 6 / 3 |
| Stream Joint | 1221-2112-12 | 4 / 6 / 2 |
| Stream Motion | 21-111221221 | 7 / 4 / 1 |

Joint worked well on “missed it” and “on and on”. Motion did well
on the streamed torch and dog stories. The three calls to turn it off
were easy to follow but lacked escalating urgency. “Only just” sounded
too firm for a faint voice. CPU file and streaming playback of “Hurry
up” were clear with a longer pause in the stream. I heard no obvious
clicks or unintended loops in these samples.

I compared the level-matched original, Inverted and Joint in four
extreme cases on the full panel.

- 211-0031-8 improved 30 cents. Both voices rush back into narration
  after “What hasn't?”. The original allows a long breath.
- 05-0012-4 lost 77 cents. The voice is recognisably British, though
  Cori links “it was in fact a sledge” with much less effort. The
  synthetic commas break this into a sequence of separate statements.
- 211-0015-5 improved clause timing by 81 ms. Joint gives the list
  more room. The original has clearer changes in breath and weight.
- 05-0029-7 worsened by 93 ms. Both miss the long rest after “repose”
  and the original's softer, almost confidential “once, however”.
  The speech-only error hides the separate gap problem.

## Repeated inventory speech

Take the first two distinct clips in sorted order per exact match of
at least three words and terminal punctuation. This gives 118 clause
pairs, 29 within a chapter, 397 words and 2,181 common voiced points.
Freeze the three readers on isolated clause text. The median between
the two real readings is 5.776 dB mel distance, 141.4 cents and 20 ms.
Inverted against the first and second gives 5.323 / 5.325 dB,
145.2 / 133.2 cents and 19.57 / 19.91 ms. Joint gives 5.304 / 5.379 dB,
145.2 / 138.6 cents and 19.07 / 20.25 ms. This is training material,
and the originals have different surrounding contexts. A smoothed
prediction near the centre can score well while sounding monotonous.
These measurements do not establish speaker similarity or a lower bound.

I listened to both real clips followed by Inverted and Joint at matched
levels. In “my brother said” (059) both originals have very similar
pitch and a more audible breath. In “please tell me the way” (113)
the second request is much more insistent. Both synthetic versions
miss this contrast. “For God's sake” (015) varies in stress and
sibilant duration. “I know not” (041) varies in final length. The
synthetic questions about the common (047) and Sunbury (055) lack
some of the lightness and changes in emphasis of the originals.

### Does surrounding prose recover the difference?

Render the 236 complete source passages from text for each reader and
isolate the matching words on their own clocks. One pair has identical
input text. Measure the signed change from first to second occurrence
on 2,136 shared voiced points and 397 words. Compare RMS level relative
to each clause's mean word level. The no-change predictor has zero
difference between the two readings.

| Measure | Recorded median absolute change | Inverted | Range six mean | Joint | Joint change MAE | No-change MAE |
|---|---:|---:|---:|---:|---:|---:|
| Pitch in cents | 142.86 | 72.78 | 70.67 | 72.65 | 211.17 | 210.05 |
| Duration in ms | 20.00 | 0 | 0 | 0 | 38.10 | 39.47 |
| Relative level in dB | 1.57 | 0.47 | 0.53 | 0.55 | 1.88 | 1.85 |

Joint leaves 237 of 397 word durations unchanged, Inverted 270 and
Cori 52 on the respective 11.61 and 10 ms clocks. Pearson correlation
of Joint changes with Cori's was .218 for pitch, .314 for duration
and .178 for relative level. Errors include alignment and tracker
variation. Context, recording conditions and delivery can all change
together. This small observational comparison cannot separate them.

In the contextual replay the second “please tell me the way” rises
slightly in Joint. The original sounds much more urgent. “For God's
sake” lacks the second original's stretched consonant. The two readings
of “I know not” remain similar in length. In the Sunbury question the
original shifts emphasis more distinctly. Raising pitch variation
indiscriminately could make the differences less appropriate.

Next train a passage encoder with preceding text and a paired loss on
repeated phrases in the fitting inventory. Reserve disjoint phrases
and chapters for assessing direction, magnitude and audible contrast.
Compare to the same architecture without the paired loss and without
context. Test streaming without future text and listen on new prompts.

## Rebuild

Use the [lab setup](../../docs/control-lab.md) and [Range six mean](neural-mixture.md)
with a fresh output root. Keep models, recordings and all reports local.

```bash
p=local/rhythm
w=local/cori-speech
r=local/mixture/range/range-k6-mean
mkdir "$p"
for i in 0 1; do
  python -m experiments.neural.rhythm_data "$p/data-$i.pt" --index "$i" --shards 2
done
python -m experiments.neural.rhythm_data "$p/singles.pt" --singles
python -m experiments.neural.rhythm_trials "$p" "$p/fit"
python -m experiments.neural.rhythm_trials "$p" "$p/repeat" --modes split joint --seeds 655 656 657 658
python -m experiments.neural.rhythm_trials "$p" "$p/chapters" --chapters --modes joint motion
ln -s repeat/joint "$p/again"
for i in full stream confirm; do
  opts=()
  split=()
  models=("$w/inverted" "$r" "$p/fit"/{one,split,joint,motion})
  if test "$i" = stream; then opts=(--stream); fi
  if test "$i" = confirm; then
    models=("$w/inverted" "$r" "$p/fit"/{split,joint,motion} "$p/again")
    split=(--remainder)
  fi
  python -m experiments.neural.cadence_data "$p/$i" --models "${models[@]}" "${opts[@]}" "${split[@]}"
  python -m experiments.neural.reliable_score "$p/$i" "${models[@]##*/}" --retimed "${split[@]}"
  python -m experiments.neural.pace_score "$p/$i" "${models[@]##*/}" "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" inverted range-k6-mean joint motion "${split[@]}"
done
python -m experiments.neural.rhythm_audit "$p"
python -m experiments.neural.rhythm_variation "$p/variation" "$w/inverted" "$r" "$p/fit/joint"
python -m experiments.neural.rhythm_context "$p/context" "$w/inverted" "$r" "$p/fit/joint"
for i in fresh live; do
  opts=()
  prompt=modern-rhythm
  if test "$i" = live; then opts=(--stream); prompt=modern-rhythm-stream; fi
  for m in "$w/inverted" "$p/fit"/{split,joint,motion}; do
    python -m experiments.evaluation.modern_readings "$p/$i/${m##*/}" attention --models "$m" --prompts "experiments/protocols/$prompt.json" --corpus "$w/dash-joins/four-books/clips.json" "${opts[@]}"
  done
done
while read -r i m seed; do
  python -m experiments.evaluation.listening_pairs "$p/$i/inverted/attention" "$p/$i/$m/attention" "$p/ab-$i-$m" --seed "$seed"
done <<'PAIRS'
fresh split 12995857868667848984
fresh joint 7071183606053842909
fresh motion 15165379229613589392
live split 2573283590466905210
live joint 7041633729856361394
live motion 13016310849069586684
PAIRS
t='“Hurry up,” she called. We were already running as fast as we could.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fit/joint" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/joint" -o "$p/cpu-stream.wav"
```
