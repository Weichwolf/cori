# Book sampling for word pitch corrections

The [word label study](neural-word-labels.md) improved pitch error on
the reserved Secret Agent passages. The four-book result was mixed.
Of the 6,220 available fitting groups, 3,235 come from Secret Agent
and 100 from A Guide to Men. A uniform draw over groups assigns about
52% of sampled groups to the added book and 1.6% to Guide.

## Matched fits

Rebuild the text-only controls and the two sets of targets from the
word label study. Hold the reader, timing, model width, seeds 601
and 602, batch size of 64 groups and 400 optimizer updates fixed.
Freeze the original four development tracks before the training
labels are attached.

Sample uniformly within each book. The pooled condition selects a
book in proportion to its group count. Tempered sampling selects it
in proportion to the square root of that count. Equal sampling
assigns each book one fifth of the probability. The first three arms
use the same ordinary targets with the checked support mask. Wide
support uses every ordinary word with at least two voiced reference
frames and sufficient predicted voicing. The interval arm adds
0.35 times the smooth L1 error in pitch differences within a clause,
using pairs up to four words apart.

| Arm | Book weighting | Ordinary pitch supervision | Interval loss weight |
|---|---|---|---:|
| Pooled | Group count | Matched support | 0 |
| Tempered | Square root | Matched support | 0 |
| Equal | Equal probability | Matched support | 0 |
| Wide | Group count | All voiced | 0 |
| Tempered wide | Square root | All voiced | 0 |
| Intervals | Square root | All voiced | 0.35 |

## Independent evaluation

Reserve all 27 audio sections of *The Scarlet Letter* v2 from fitting.
An earlier recording screen sampled archive sections 1 and 14.
The [new protocol](../protocols/scarlet-letter-development.json) identifies
16 paragraphs from archive sections 6 and 20, corresponding to chapters
III and XVII. It pins the exact Gutenberg text. The full recordings
for both sections are opened only after all seven text-only readers
have produced frozen Vocos WAVs and control hashes. The source edition
credits Cori Samuel. [LibriVox edition](https://librivox.org/the-scarlet-letter-by-nathaniel-hawthorne-2/)

The earlier four-book evaluation uses the 109 passages after the
first 64 in the deterministic cadence panel. Keep these as
development chapters. The [modern prompts](../protocols/modern-word-balance.json)
cover contrastive stress, questions and transitions in new text.
They have no reference audio. Keep the reserved whole-book Dickens
evaluation separate.

## Results

Eleven of the sixteen new passages aligned exactly, covering 694
words. No declared passage shared twelve consecutive words with an
inventory fitting group. The earlier development panel covered 2,905
words across 109 passages. Word timing controls and all controls
outside the pitch residual were identical.

| Reader | Scarlet median F0, cents | Scarlet direction agreement | Four-book median F0, cents | Four-book median mel, dB |
|---|---:|---:|---:|---:|
| Parent | 131.88 | 83.70% | 119.44 | 5.336 |
| Pooled | 130.65 | 83.48% | 118.08 | 5.334 |
| Tempered | 131.55 | 83.26% | 117.82 | 5.350 |
| Equal | 134.27 | 83.59% | 117.82 | 5.344 |
| Wide | 126.73 | 84.70% | 116.23 | 5.344 |
| Tempered wide | 128.30 | 85.59% | 116.76 | 5.346 |
| Intervals | 126.42 | 85.37% | 116.23 | 5.339 |

Intervals reduced the equally weighted passage mean F0 error by 6.66 cents
on the new recordings. The descriptive paired bootstrap interval over
passages was [−9.92, −3.49] cents and does not account for shared chapters.
Chapter XVII improved from 121.11 to 107.56 cents at the median. Chapter III
increased from 143.16 to 148.79 cents. The broader word mask transferred
more consistently across the panels than book weighting alone. All new
passage mel medians stayed between 5.620 and 5.633 dB. This result supports
keeping Wide and Intervals as comparison candidates. The WAV output was
not available for direct listening in this session.

## Reproduce

```sh
. local/env.sh
sources="$PWD/local/cori-speech/catalog-92/sources"
run="$sources/secret-agent-v2/word-balance"
scarlet="$sources/scarlet-letter-v2"
mkdir -p "$run"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$scarlet"
python -m experiments.neural.word_label_trials freeze "$sources/secret-agent-v2/inventory" "$run/controls.pt"
python -m experiments.neural.word_label_trials labels "$run/controls.pt" "$run/labels.pt"

for name in pooled tempered equal wide tempered-wide intervals; do
  case "$name" in
    pooled) options=() ;;
    tempered) options=(--book-balance .5) ;;
    equal) options=(--book-balance 1) ;;
    wide) options=(--all-voiced) ;;
    tempered-wide) options=(--all-voiced --book-balance .5) ;;
    intervals) options=(--all-voiced --book-balance .5 --interval-weight .35) ;;
  esac
  python -m experiments.neural.word_label_trials fit "$run/labels.pt" "$run/$name" --labels ordinary "${options[@]}"
done

models=(--model parent local/cori-speech/neural/neural.pt)
for name in pooled tempered equal wide tempered-wide intervals; do
  models+=(--model "$name" "$run/$name/ordinary.pt")
done
python -m experiments.evaluation.willows_panel "$scarlet/book.txt" "$run/frozen" --edition scarlet-letter "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$scarlet" --development 6 20

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$scarlet" "$run/frozen" "$run/scored" \
  --edition scarlet-letter --accents --whisper-model "$asr/small-en"
```

For the four-book comparison, stream `tools.cadence_data.sample(False, True)`
using `tools.turn_playback.streamed` with Vocos and the seven checkpoints.
Then run `experiments/evaluation/rhythm_metrics.py` with their labels and `--remainder`.
