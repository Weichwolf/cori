# Separating pace from melody and predicting unprinted pauses

Keep [Diction](neural-phrase.md) as the default. Two trials address different
timing errors. The first replaces the phone duration predictor. The second
predicts a silence phone at a word boundary inside a clause. Neither trial
uses target audio for inference.

## Separate duration predictor

Carry the embedding, encoder and duration layers from Diction alongside the
larger acoustic model. These 122,433 extra parameters predict the number of
frames per phone once per utterance. The acoustic network still uses its own
embedding and encoder. Keep the timing donor's pronunciations and pause model.
No training is required. Reuse both acoustic seeds from the phrase study.

| Combination | Median duration ratio | Word ms median / p90 | Median mel dB | Median pitch cents | Pitch span cents | Word pitch correlation |
|---|---:|---:|---:|---:|---:|---:|
| Diction | .983 | 30 / 90 | 5.58 | 109.67 | 568 | .716 |
| Phrase 322 with Diction pronunciations | .958 | 30 / 100 | 5.43 | 104.96 | 582 | .732 |
| Phrase 322 with Diction timing | .983 | 30 / 90 | 5.49 | 104.96 | 596 | .731 |
| Phrase 323 with Diction timing | .983 | 30 / 90 | 5.53 | 107.56 | 606 | .724 |

Joint alignment matched 859 words per model across 32 chapter-six development
readings. The separate clock restored the duration ratio and
kept much of the pitch gain. The 0080 A/B still lacks the breath after “eyes”.
The modern phone question remains flat and the dialogue has a quiet pitched
tail. In anonymous active-level matched listening (seed 632907426469576583,
Diction first input folder), I preferred Diction seven times and Clock 322
twice, with one tie. In alphabetical prompt order the choices were A, B, A,
B, B, B, B, B, tie, A. Treat this as a single listening pass.

## Unprinted pauses

Extract one example per internal boundary with at least two words on each
side from the intact training clauses. The label is an aligned silence phone
lasting at least 120 ms. Among 88,595 eligible training boundaries 1,636
qualified. Tracks 5, 110, 211 and 326 contributed 3,098 validation boundaries,
including 44 positives. No locked chapter was used. This label covers pauses
with or without an audible inhalation.

The lexical model uses word classes, position, syllable estimates and
punctuation. The syntax model also uses part of speech, dependencies,
subtree edges and arcs crossing the boundary. Parse pretokenized clauses.
A frozen English parser only sees text. Two small classifiers per feature
set use hidden sizes 96 and 32, dropout .2, AdamW and binary cross entropy.
Train for 12 epochs on CUDA with seeds 322 and 323 and average probabilities.
Each fit took 1.2 to 2 seconds on RTX 3060 excluding parsing and loading.

| Features | Threshold | Selected | Actual ≥120 ms | Actual 0 ms | Median observed gap |
|---|---:|---:|---:|---:|---:|
| Lexical | .4 | 11 | 6 | 2 | 210 ms |
| Syntax | .4 | 28 | 14 | 7 | 115 ms |
| Lexical | .6 | 1 | 1 | 0 | 260 ms |
| Syntax | .6 | 15 | 11 | 2 | 210 ms |

These validation counts precede the one-break-per-clause playback limit.
Use the highest score above threshold in each clause and a fixed duration
based on the validation median. Durations are provisional. The acoustic
network and vocoder render the additional silence phone in context.

At .6 all 32 chapter-six WAVs were byte-identical to Diction. Two of eight
additional new prompts triggered the predictor. In randomized pairs I
preferred both pauses, after “phone” in the bus example and “screen” in
the instructions example. The transition sounded like a short intake of
air. There is no independent reference for either text.

At .4 three chapter-six WAVs changed. In 0020 the gap before “he” increased
from zero to 120 ms against 290 ms in the recording. In 0006 and 0080 the
model added 110 ms before “where” and “before” respectively where Cori read
straight through. In 0080 it still missed the 320 ms gap before “did”.
Gap MAE rose from 16.82 to 16.95 ms and new gaps over 35 ms rose from three
to five. Reject the lower threshold. The conservative model remains optional
due to limited evidence, parser overhead and low recall.

## Reproduction

Use the local [lab setup](../../docs/control-lab.md) and [phrase models](neural-phrase.md).
Use fresh output directories. Keep the experimental parser isolated from
ordinary CLI playback. The parser uses spaCy 3.8.21 and en_core_web_sm 3.8.0.

```bash
w=local/cori-speech
for seed in 322 323; do
    python -m training.fit.reading_clock "$w/phrase$seed/attention.pt" "$w/diction/attention.pt" "$w/clock$seed"
    python -m experiments.evaluation.reading_trials "$w/clock$seed/attention.pt" "$w/test-clock$seed"
done
python -m experiments.evaluation.reading_alignment "$w/clock-first" "$MFA_ROOT_DIR/pretrained_models" \
    "$w"/test-{diction,phrase-diction,clock322,clock323}
python -m experiments.evaluation.modern_readings "$w/new-clock322" attention --models "$w/clock322"
python -m experiments.evaluation.listening_pairs "$w"/new-{diction,clock322}/attention "$w/clock-pairs" --seed 632907426469576583
python -m pip install --target local/syntax --cache-dir local/pip-cache --only-binary=:all: \
    spacy==3.8.21 https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m training.fit.reading_breaks "$w" "$w/lexical-breaks"
for name in breathe breath-short; do
    flags=()
    if [[ $name == breath-short ]]; then flags+=(--threshold .4 --seconds .115); fi
    PYTHONPATH=local/syntax python -m training.fit.reading_breaks "$w" "$w/$name" --syntax \
        --checkpoint "$w/diction/attention.pt" "${flags[@]}"
    PYTHONPATH=local/syntax python -m experiments.evaluation.reading_trials "$w/$name/attention.pt" "$w/test-$name"
    python -m experiments.evaluation.reading_alignment "$w/words-$name" "$MFA_ROOT_DIR/pretrained_models" \
        "$w/test-diction" "$w/test-$name"
done
PYTHONPATH=local/syntax python cori.py attention \
    "When I finally looked up from the map on my phone the bus had already gone." \
    --models "$w/breathe" -o local/bus.wav
```
