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
The [new protocol](../protocol/scarlet-letter-development.json) identifies
16 paragraphs from archive sections 6 and 20, corresponding to chapters
III and XVII. It pins the exact Gutenberg text. The full recordings
for both sections are opened only after all seven text-only readers
have produced frozen Vocos WAVs and control hashes. The source edition
credits Cori Samuel. [LibriVox edition](https://librivox.org/the-scarlet-letter-by-nathaniel-hawthorne-2/)

The earlier four-book evaluation uses the 109 passages after the
first 64 in the deterministic cadence panel. Keep these as
development chapters. The [modern prompts](../protocol/modern-word-balance.json)
cover contrastive stress, questions and transitions in new text.
They have no reference audio. Keep the reserved whole-book Dickens
evaluation separate.

## Reproduce

```sh
. local/env.sh
sources="$PWD/local/cori-speech/catalog-92/sources"
run="$sources/secret-agent-v2/word-balance"
scarlet="$sources/scarlet-letter-v2"
mkdir -p "$run"
python tools/fetch_catalogue_book.py scarlet-letter "$scarlet"
python tools/word_label_trials.py freeze "$sources/secret-agent-v2/inventory" "$run/controls.pt"
python tools/word_label_trials.py labels "$run/controls.pt" "$run/labels.pt"

for name in pooled tempered equal wide tempered-wide intervals; do
  case "$name" in
    pooled) options=() ;;
    tempered) options=(--book-balance .5) ;;
    equal) options=(--book-balance 1) ;;
    wide) options=(--all-voiced) ;;
    tempered-wide) options=(--all-voiced --book-balance .5) ;;
    intervals) options=(--all-voiced --book-balance .5 --interval-weight .35) ;;
  esac
  python tools/word_label_trials.py fit "$run/labels.pt" "$run/$name" --labels ordinary "${options[@]}"
done

models=(--model parent local/cori-speech/neural/neural.pt)
for name in pooled tempered equal wide tempered-wide intervals; do
  models+=(--model "$name" "$run/$name/ordinary.pt")
done
python tools/willows_panel.py "$scarlet/book.txt" "$run/frozen" --edition scarlet-letter "${models[@]}"
python tools/fetch_catalogue_book.py scarlet-letter "$scarlet" --development 6 20

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python tools/willows_score.py "$scarlet" "$run/frozen" "$run/scored" \
  --edition scarlet-letter --accents --whisper-model "$asr/small-en"
```

For the four-book comparison, stream `tools.cadence_data.sample(False, True)`
using `tools.turn_playback.streamed` with Vocos and the seven checkpoints.
Then run `tools/rhythm_metrics.py` with their labels and `--remainder`.
