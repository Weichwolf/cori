# Repeated clause openings

Keep Inverted. The inner improvement in pitch did not carry through to
a convincing difference in the validation audio or fresh prose. Changing
the pitch tracker settings alone changed several apparent large wins
and losses.

## Experiment

Within each sentence and paragraph, compare the opening words of each
punctuation-bounded clause with all earlier clauses. Skip an initial
and, or, but or nor when another word follows. Retain boundaries with
at least one matching word. This also catches incidental matches such
as two unrelated noun phrases starting with “the”. Measure the boundary
at the actual start, including any conjunction. In streaming the search
is limited to the current input chunk.

Freeze Inverted controls and PCM on 812 inventory passages. Split 953
boundaries by clip ID as in [Cadence](neural-cadence.md), 760 fit and
193 inner. Regress the recording minus generated gap in ms, the previous
word's late pitch and both halves of the following word in cents. Use
the aligned silence labels and predicted silence frames respectively.
Require two voiced frames per measured half. Fit median residuals were
−0.25 ms, +27, −28 and −35 cents.

Use seven cues for conjunction, matching prefix length, adjacency,
number of earlier matches, comma, semicolon and multi-word match.
The lexical models add the existing 148 boundary features. A single
SiLU layer feeds a zero-initialized linear layer and tanh. Optimize
smooth L1 with beta 0.5 averaged over the four targets and the signed
pitch change across the boundary. Scale by 150 ms and 173.12 cents.
Use full batches, AdamW at .012 and seeds 561–564. Mean normalized
absolute error across seeds at steps 0, 5, 15, 40, 100 and 200 follows.
Pitch averages the three halves and the change.

| Inputs | Width | Pause | Pitch | Four fits, GPU seconds |
|---|---:|---|---|---:|
| 7 | 16 | .6582 / .6582 / .6586 / .6569 / .6672 / .6736 | 1.2256 / 1.2124 / 1.2043 / 1.1975 / 1.1960 / 1.1961 | 1.65 |
| 155 | 16 | .6582 / .6592 / .6671 / .7201 / .7466 / .8134 | 1.2256 / 1.2149 / 1.1988 / 1.2321 / 1.2919 / 1.3647 | .93 |
| 155 | 64 | .6582 / .6588 / .6847 / .7254 / .7976 / .8410 | 1.2256 / 1.2001 / 1.2232 / 1.2642 / 1.3217 / 1.3892 | .94 |

Peak allocated GPU tensors were 19 MiB during fitting. Freezing the
parent took about 160 seconds. Refit the seven-cue model on all 953
boundaries at 40 steps for pause and 100 for pitch. Average four seeds
and apply one correction type at a time. The pitch variant preserves
durations. Changing silence length can affect acoustic prediction.

## Validation and listening

Freeze all three text-only readings before comparison with tracks 5,
110, 211 and 326. Nineteen passages contain 20 matches with 19 usable
pitch changes. Mean absolute errors and paired 95% bootstrap intervals
for the change in error, resampling whole passages 10,000 times, follow.

| Variant | Pause ms | Pitch change cents | Adjacent pitch cents |
|---|---:|---:|---:|
| Inverted | 91.42 | 341.02 | 198.17 |
| Pause | 92.24 [−2.55, 3.98] | 367.45 [−1.31, 60.36] | 206.90 [−0.64, 20.97] |
| Pitch | 91.42 [0, 0] | 342.10 [−102.00, 76.09] | 198.35 [−36.93, 26.72] |

I compared matched-level originals, Inverted and Pitch on the largest
measured win and loss. On “brought to bear, and the town” the original
took a more audible breath. On “the train, and the burning county” both
synthetic versions sounded similar, despite the reported 431-cent
regression. Neither correction restored the separate emphasis of “that
he” in 110-0033-11. On the new panel I heard all nine changed anonymous
Pitch pairs and three Pause pairs (photo, queue and where). Both versions
of “one queue” had a regular beat and “we need” lacked a building emphasis.
No clear preference, loops or clicks. Three controls matched exactly in
both comparisons. Pitch also rendered the train list on CPU.

## Tracker sensitivity

For a diagnostic only, re-extract both sides from the 22,050 Hz WAV
excerpts instead of using the original full-clip F0 track. Run Praat at
70, 85 and 110 Hz floors with a 420 Hz ceiling. Keep the same 19 usable
boundaries across settings. Pitch change MAE was 306/330/249 cents for
Inverted, 304/356/253 for Pause and 307/329/245 for Pitch. Seven boundaries
showed over 200 cents of variation on at least one signal. On “the train”
the Pitch estimate was +359/−465/+368 cents while the original yielded
+452/+467/+516. The floor changes the analysis window and voicing decisions.
These numbers do not establish which estimate is correct. Investigate
reliability on training recordings before using boundary pitch for scaling.

## Rebuild

Follow the [setup](../../docs/control-lab.md) through Inverted. Use fresh folders.

```sh
w=local/cori-speech
python -m experiments.neural.parallel_data local/parallel-train
python -m experiments.neural.parallel_trials local/parallel-train --train "$w/parallel-pilot"
python -m experiments.neural.parallel_data local/parallel-valid --models "$w"/{inverted,parallel-pilot/{pause,pitch}}
python -m experiments.neural.parallel_trials local/parallel-valid --score inverted pause pitch
python -m experiments.neural.parallel_audit local/parallel-valid
for m in inverted parallel-pilot/pause parallel-pilot/pitch; do
  python -m experiments.evaluation.modern_readings "local/parallel-new/${m##*/}" attention --models "$w/$m" --prompts experiments/protocols/modern-parallel.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs local/parallel-new/{inverted,pause}/attention local/parallel-ab-pause --seed 7469600613650943443
python -m experiments.evaluation.listening_pairs local/parallel-new/{inverted,pitch}/attention local/parallel-ab-pitch --seed 7696866859216990999
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'The train was late, the platform was empty, and the screen was blank.' --models "$w/parallel-pilot/pitch" -o local/parallel-cpu.wav
```
