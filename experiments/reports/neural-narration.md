# Does the narration tell us how Cori reads a quotation?

Keep Inverted as the neural default. No candidate justified a longer run.

## Context experiment

Preserve blank lines and put question and exclamation marks inside closing
quotes. Of 786 mixed inventory passages, 351 contain paragraph breaks.
One of 1,500 quoted spans lacked a usable style target. Split by the first
SHA-256 byte of the clip ID (below 51 for inner validation), giving 1,189
fit and 310 inner spans. Fit residuals against frozen Inverted readings
using the [five style targets](neural-style.md).

Each experiment used four seeds (541–544), a 32-unit SiLU hidden layer,
25% dropout, full batches, AdamW at 0.006 and smooth L1 with beta 0.4.
Clip target units to ±3 and gradient norm to 1. Choose steps by average
normalized absolute error on the first four targets. Refit all four seeds
on all inventory examples and average predictions. The five CUDA sweeps
took 0.8–1.5 seconds each after feature extraction, with up to 358 MiB
allocated. Freezing the parent readings dominates the cost.

| Input | Inner error at 0 / 5 / 15 / 40 / 100 / 200 steps | Steps | Quote pitch MAE (cents) | Word duration MAE (ms) |
|---|---|---:|---:|---:|
| Inverted | — | 0 | 229.0 | 40.56 |
| Local structure | 1.017 / 1.006 / .989 / .990 / .989 / .990 | 100 | 248.1 | 39.79 |
| Reporting verbs and boundaries | 1.017 / .996 / .984 / .982 / .977 / .984 | 100 | 241.0 | 39.48 |
| Quote BERT | 1.017 / .988 / .982 / .998 / 1.055 / 1.086 | 15 | 247.3 | 41.07 |
| Quote and prior narration | 1.017 / .985 / .974 / .987 / 1.048 / 1.093 | 15 | 246.2 | 41.72 |
| Quote and both neighbours | 1.017 / .979 / .966 / .974 / 1.019 / 1.050 | 15 | 234.1 | 41.31 |

Final columns average errors over 54 quoted regions in 30 validation
passages from tracks 5, 110, 211 and 326. Freeze all six sets of text-only
frames and audio before scoring any against recordings. These means have
different aggregation from the project median targets. This small repeated
development panel cannot establish generalization to new books.

Pool each turn separately. For adjacent narration within the paragraph,
pool up to 12 nearby tokens including punctuation. BERT sees the entire
respective turn. Past includes the full quote. Streaming uses only the
existing released input chunks, with no additional wait. Available left
and right neighbours dropped from 585/630 to 488/573 on inventory
(1,512 quote fragments) and from 21/22 to 19/21 on validation (54).
Changing the line after “I thought you were coming home” to “Her voice
broke” raised predicted early/late register by 65/72 cents in full text.
Streaming had already released the quote and gave zero change.

I heard all 13 changed anonymous level-matched pairs on the 16 fresh
prompts with both neighbours. Three controls were identical. The lift on
“coming home” sounded odd. “Come back here” sounded too similar for
whispering and shouting. No obvious clicks or loops. On level-matched
historical excerpts the largest measured improvement (110-0003-7,
384 to 176 cents on the last quote) sounded subtle. Both readings blurred
“stock kisses” towards “stop kisses”. On the largest regression
(110-0033-11, 174 to 344 cents), the original clearly re-attacked each
“that he” in the list. Both models ran the last two items together.
The voice was recognizable but flatter, with less distinct breaths.

## Level of projected speech

Screen for a nearby explicit call including “called out”, excluding bare
“called”. The heuristic can still mistake an action for a reporting verb.
Measure the mean word level error of each call relative to all unquoted
words in the passage. Split by SHA-256 of clip ID modulo five. Only the
gain calibration is held out within inventory. The underlying reader has
seen this material. Compare the training fold median against four-seed
ensembles (551–554) with 2 or 8 hidden units, 60 AdamW steps at 0.02,
smooth L1 beta 2 and predicted gains limited to 0–5 dB.

Across 68 calls pooled absolute error was 3.31 dB unchanged, 2.74 for
the median, 2.77 for width 2 and 2.85 for width 8. Applying fold medians
to the parent PCM with a 50 ms smoothed envelope excluding silence gave
2.74 dB and improved 44 cases. Full inventory median was +2.17 dB.
No eligible examples occurred in the 30 validation passages.

I heard all eight changed fresh anonymous pairs. “Stop!” and “Quick”
still lacked force, with no clear overall preference. Four controls
matched exactly. Both experimental checkpoints rendered on CPU with CUDA
hidden. The gain experiment remains optional. Next compare how well a
sentence model predicts resets and pauses between parallel clauses,
including repeated openings, against Cori and the unchanged reader.

## Reproduce

Use the [lab setup](../../docs/control-lab.md) through Inverted. Use fresh folders.

```sh
w=local/cori-speech
python -m experiments.neural.style_data local/narration-train --layout
python -m experiments.neural.narration_trials local/narration-train "$w/narration-pilot"
python -m experiments.neural.style_data local/narration-valid --layout --models "$w"/{inverted,narration-pilot/{local,verb,sentence,past,context}}
python -m experiments.neural.style_score local/narration-valid inverted local verb sentence past context --layout
python -m experiments.neural.narration_scope "$w/narration-pilot"
python -m experiments.neural.call_trials local/narration-train/inverted "$w/call-level"
for panel in narration calls; do
  candidate=narration-pilot/context
  seed=8254208944002923002
  if [ "$panel" = calls ]; then
    candidate=call-level
    seed=14411486174171105221
  fi
  for m in inverted "$candidate"; do
    python -m experiments.evaluation.modern_readings "local/$panel-new/${m##*/}" attention --models "$w/$m" --prompts "experiments/protocols/modern-$panel.json" --corpus "$w/dash-joins/four-books/clips.json"
  done
  python -m experiments.evaluation.listening_pairs "local/$panel-new/inverted/attention" "local/$panel-new/${candidate##*/}/attention" "local/$panel-ab" --seed "$seed"
  CUDA_VISIBLE_DEVICES='' ./cori.py attention '“Come back here,” she shouted.' --models "$w/$candidate" -o "local/$panel-cpu.wav"
done
```
