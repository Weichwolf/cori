# Contextual prediction of unprinted pauses

The selected Joint 8 reader extends [Balance 348](neural-contour.md).
It inserts at most one internal pause per punctuation unit. A frozen
English text encoder now supplies context to four small classifiers.
Only the training loss sees Cori's local pitch and gap length. Playback
uses text alone. The existing speech network predicts the melody on the
new clock and the pause decoder supplies the breath.

## Local setup

Use the [lab environment](../../docs/control-lab.md). Obtain the two files from
[Google's BERT base uncased model](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594).
The encoder checks both SHA-256 digests before loading. The files occupy
421 MiB under ignored local/. No network access is needed for playback.

```bash
python -m pip install safetensors==0.8.0
root=https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594
mkdir -p local/cori-speech/bert
for f in vocab.txt model.safetensors; do
    curl -fsSL --retry 2 "$root/$f" -o "local/cori-speech/bert/$f"
done
```

## Training and selection

Use the [same inventory boundaries](neural-boundaries.md) with at least
two words on each side. Train on 88,595 examples and evaluate 3,098 on
tracks 5, 110, 211 and 326. Only 44 validation pauses reach 120 ms.
No independent test chapter enters training or selection.

- Lexical uses spelling, neighbouring word classes, approximate syllable
  counts, position and punctuation.
- Semantic also uses the last WordPiece on the left and first on the right,
  encoded by the first eight BERT layers on the whole clause including
  punctuation. Scale both 768-dimensional vectors by .25. Extremely long
  inputs use overlapping windows of up to 510 pieces plus special tokens.
- Joint adds two training targets to Semantic. Take each adjacent word's
  median F0 over at least three voiced samples. Predict five times the
  natural logarithm of the ratio to 194 Hz. Add .05 times the mean absolute
  error, zeroing missing entries. This is a proxy for local pitch. It gives no
  direct measure of perceived emphasis.

Train the same 96/32 hidden layers as the earlier study with AdamW at
.002, batches of 1,024 and seven binary gap thresholds. Average probabilities
across seeds 350–353 (A) or 354–357 (B). Select the strongest boundary per
clause at probability .5 or higher for a gap of at least 120 ms. Interpolate
the median gap length from the threshold probabilities.

| Features | Average precision at epochs 4 / 8 / 12 (A) | Same (B) |
|---|---|---|
| Lexical | .315 / .304 / .288 | .311 / .304 / .284 |
| Semantic | .525 / .536 / .491 | .525 / .542 / .513 |
| Joint | .533 / .533 / .481 | .536 / .539 / .504 |

| Candidate | Selections A / B | True ≥120 ms | Reference ≤35 ms | Overall gap MAE ms |
|---|---:|---:|---:|---:|
| No insertions | 0 / 0 | 0 / 0 | 0 / 0 | 6.498 / 6.498 |
| Semantic 8 | 31 / 32 | 17 / 17 | 10 / 10 | 6.178 / 6.163 |
| Joint 4 | 27 / 26 | 16 / 15 | 7 / 7 | 6.083 / 6.022 |
| Joint 8 | 31 / 35 | 18 / 19 | 9 / 11 | 6.043 / 6.062 |

The richer text features improve ranking over the previous syntax models
(about .44). Additional pitch supervision improves timing more clearly
than ranking. An exploratory threshold sweep on all eight Joint 4 models
at .75 reduced MAE to 5.663 ms but selected just 14 gaps, including 12
true positives. That choice would omit all seven Joint 8 development
insertions. Keep the existing .5 operating point for now. False pauses
and low recall remain limitations.

## Waveform comparison

Freeze 32 text-only chapter-six renders per checkpoint before alignment.
Each reader matched 859 words with 30 ms median duration error. Gap MAE
covers 827 boundaries including punctuation. Chapter six has been used
for selection many times. The comparison does not establish performance
on new books.

| Reader | Median mel dB | Median pitch cents | Word pitch correlation | Gap MAE ms |
|---|---:|---:|---:|---:|
| Balance 348 | 5.32 | 98.95 | .734 | 16.89 |
| Joint 4 A | 5.31 | 96.20 | .755 | 15.42 |
| Joint 4 B | 5.31 | 97.56 | .751 | 15.79 |
| Joint 8 A | 5.31 | 96.20 | .755 | 15.28 |

Joint 8 A improved all seven changed pitch medians and six mel medians.
Resampling passages gave mean changes of −2.60 cents [−5.24, −.76] and
−.042 dB [−.090, −.005]. The paired gap MAE change interval reached zero
[−3.34, 0] ms. The other 25 readings dilute these changes.

| Passage | Pause after | Original ms | Balance ms | Joint 8 A ms |
|---|---|---:|---:|---:|
| 0009 | out | 290 | 0 | 320 |
| 0020 | friend | 290 | 0 | 280 |
| 0037 | grace | 0 | 0 | 290 |
| 0053 | circle | 250 | 0 | 290 |
| 0055 | usefulness | 510 | 0 | 350 |
| 0080 | eyes | 320 | 0 | 310 |
| 0099 | authors | 230 | 0 | 250 |

I heard each original followed by two level-matched readings in randomized
order. I preferred the grouping with a pause on all seven, including 0037
where the original pauses later after “mind”. The new pause helps separate
the phrases there but misses Cori's phrasing. In 0080 the short breath
restored the transition into “did not escape”. The original still stresses
“every day” more. In 0009 a second break after “again” is missing. “Circle”
remains indistinct. I heard no obvious clicks, loops or repeated syllables.

On the earlier modern boundaries set I preferred Joint 4 A on map, light,
radio and roof. On twelve fresh prompts I preferred Joint 8 A on laptop,
reader, signal, station and upload. All seven other WAVs were identical
to Balance. The breaks prevented “uploading the power” and similar unintended
word groupings. The order was concealed until after listening, but the
treatment is easy to hear. These are impressions from one listening pass.

A clean rebuild reproduced all twelve new WAVs byte for byte. The CPU
version of laptop also had a clear break after “morning”. A stream of the
twelve prompts produced 54.57 seconds of audio in 9.81 seconds including
startup. Cold first audio took 4.38 seconds with another job running.
Warm median first chunk took 52 ms, real-time factor .067 and peak decoder
block discrepancy .17 PCM units. In a separate four-thread CUDA timing,
median warm text-to-frame preparation took 10.94 ms versus 3.08 for Balance.

## Reproduction

Start with Balance 348 and use fresh output folders. Reuse frozen
test-balance348 readings if available. The two ensembles can share
frozen text features as in the original run.

```bash
w=local/cori-speech
base="$w/bands/balance348/attention.pt"
python -m training.fit.semantic_trials "$base" "$w/semantics"
python -m training.fit.semantic_trials "$base" "$w/semantics2" --seeds 354 355 356 357
for n in semantics/joint4 semantics2/joint4 semantics/joint8; do
    python -m experiments.evaluation.reading_trials "$w/$n/attention.pt" "$w/test-${n/\//-}"
done
python -m experiments.evaluation.reading_alignment "$w/semantic-read" "$MFA_ROOT_DIR/pretrained_models" \
    "$w"/test-{balance348,semantics-joint4,semantics2-joint4,semantics-joint8}
python -m experiments.evaluation.paired_readings "$w/semantic-read" test-balance348
python -m experiments.neural.colour_playback local/sem8-book "$w"/test-{balance348,semantics-joint8} --seed 16881803599774353920
for row in boundaries/joint4/11525677448591918328 semantic/joint8/6214922824246401706; do
    name=${row%%/*}
    model=${row#*/}
    out=local/sem-$name
    for n in bands/balance348 semantics/${model%/*}; do
        python -m experiments.evaluation.modern_readings "$out/${n##*/}" attention --models "$w/$n" --prompts "experiments/protocols/modern-$name.json"
    done
    python -m experiments.evaluation.listening_pairs "$out/balance348/attention" "$out/${model%/*}/attention" "$out/blind" --seed "${row##*/}"
done
cp "$w/semantics/joint8/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/sem-stream --prompts experiments/protocols/modern-semantic.json
```
