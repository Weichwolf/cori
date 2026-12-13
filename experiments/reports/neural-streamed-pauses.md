# Contextual sentence pauses with early streaming output

The [combined reader](neural-combined-readers.md) retained large errors
at sentence boundaries. Several full stops on Scarlet Letter rendered at
778 ms, the lower edge of the fixed streaming range. One reference gap
after “simple energy” lasts 1,880 ms. In Secret Agent, the pause before
the reporting phrase “he continued forcibly” expanded from 380 to
1,463 ms under the earlier internal punctuation predictor.

Reuse the context features and 32-unit model from the [sentence pause
study](neural-turns.md). Fit on sentence gaps inside paragraphs. Read
the original training cache and optionally add exactly aligned clips from
Secret Agent sections 1–10. Keep entire chapters with track ID ending in
3 modulo 5 for step selection. Train seeds 621 and 622, with a maximum
of 800 optimizer updates per seed and the same 604 selection boundaries.
Refit on the eligible inventory after choosing the step.

| Fit | Fitting boundaries before refit | Selected step | Selection MAE, ms | GPU seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four books | 1,880 | 100 | 236.53 | 2.52 | 65 |
| Four books plus Secret Agent | 3,026 | 800 | 204.36 | 4.16 | 65 |

Each fit supplies contextual sentence gaps, including internal quotation
tags. Leave existing paragraph transitions in charge of explicit blank
lines. Compare the combined reader from the previous study, the mixed fit
with the existing streaming tail, and both fits with the new tail policy.
The policy emits up to six frames of trailing silence after a terminal
mark. The next chunk's leading silence makes up the remainder of the
predicted total after crediting those frames. Use the earlier streaming
tail for cuts inside a sentence. The algorithm works with the left chunk
alone when the first audio is emitted.

## Evaluation

Freeze four readers using Vocos on 12 [new Scarlet Letter paragraphs](../protocols/scarlet-letter-streamed-pauses.json)
from sections 4, 14 and 16 before loading the reference audio. The text
contains 2,148 words with no exact twelve-word run from a fitting
transcript. Reuse the previously aligned [Secret Agent panel](../protocols/secret-agent-development.json).
Render [four modern passages](../protocols/modern-streamed-pauses.json)
with reporting tags, uninterrupted narration and an explicit paragraph
break. Verify that the speech phone frame counts are identical across the
readers. Compare all word gaps and report the within-paragraph sentence
boundaries separately.

### Scarlet Letter results

All 12 passages aligned. The 2,148 word durations have a shared absolute
median error of 23.69 ms. On 72 within-paragraph sentence boundaries the
mean gap error falls from 434 ms to 175 ms for the four-book fit and
177 ms for both mixed variants. Mean acoustic quiet error falls from
439 ms to 177, 179 and 182 ms respectively. The equal-passage mean
change for deferred mixed is −261 ms [−311, −216], from a descriptive
95% bootstrap over passages.

| Reader | Sentence gap MAE, ms | Quiet MAE, ms | Median F0 error, cents | Median word mel error, dB |
| --- | ---: | ---: | ---: | ---: |
| Parent | 433.65 | 439.17 | 97.84 | 5.418 |
| Four books, deferred | 174.75 | 176.67 | 102.47 | 5.417 |
| Mixed, old tail | 176.98 | 178.61 | 101.27 | 5.417 |
| Mixed, deferred | 176.66 | 181.67 | 102.47 | 5.419 |

On `614-008` the mixed prediction lengthens a 778 ms sentence pause
to 1,347 ms, against 1,400 ms in the reference. The largest remaining
mixed error is a question on `614-005`, with 755 ms predicted against
1,540 ms measured. Across all 2,136 gaps, the P90 error drops from
70 to 62 ms for both mixed variants. The number of inserted gaps above 35 ms
and missed gaps above 100 ms matches the parent on this panel. The study
adjusts printed sentence boundaries. Pitch error rises with the new
timings, despite identical acoustic weights.

### Secret Agent development results

Six passages align in the reused panel. The 34 within-paragraph sentence
seams have 258 ms mean gap error for the combined parent, 243 ms for the
four-book fit, 196 ms for the mixed fit with the old tail, and 189 ms for
the deferred mixed fit. Mean acoustic quiet error is respectively 264,
248, 192 and 201 ms. The equal-passage paired interval for the deferred
mixed gap error relative to the parent is [−97, +150] ms about a point
estimate near zero. Thus the pooled reduction is concentrated in passages
with more or larger errors.

At the reporting tag on `515-010`, the parent estimates 1,463 ms against
a 380 ms reference. Both mixed variants estimate 406 ms. The reporting
gap is inside one streamed chunk. The context predictor accounts for
this improvement.

### Playback

With Vocos, four CPU threads emitted the first PCM in 3.37 seconds while
the input pipe still contained only the first sentence. Feeding the
sentence and continuation separately produced the same 245,248 bytes as
sending the complete text at once. This tests one marked seam without
buffered lookahead. Timing includes the Python start and model load.

The standalone CLI rendered a new quotation with its reporting tag as
6.10 seconds of 22.05 kHz mono PCM. The four modern passages have blinded
level-matched pairs. Reference-first excerpts target the improved pause
on `614-008`, the remaining error on `614-005`, and the reporting tag on
`515-010`. Direct listening audio was unavailable to the reviewer. Keep
the mixed fits as timing candidates for the next listening comparison.
The [waveform pause study](neural-waveform-pauses.md) applies the same gap
schedule to the rendered parent and measures what changes when it keeps
the spoken samples intact.

## Reproduction

Use the preceding [combined reader](neural-combined-readers.md) and the
aligned inventories from the [sentence pause](neural-turns.md) and
[inventory scale](neural-inventory-scale.md) studies.

```bash
. local/env.sh
r=local/streamed-pauses
s=local/cori-speech/catalog-92/sources/secret-agent-v2
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-streamed-pauses.json
parent=local/combined-readers/models/combined-573.pt
mkdir -p "$r/fit"
python -m experiments.neural.turn_data "$r/fit/train.json"
python -m training.fit.turn_trials "$r/fit" --inventory "$s/inventory" --parent "$parent"
models=(--model parent "$parent")
for variant in core mixed-classic mixed; do
    models+=(--model "$variant" "$r/fit/$variant/neural.pt")
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$p" --vocoder vocos "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/book.txt" "$r/secret-frozen" \
    --edition secret-agent --vocoder vocos "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 4 14 16
```

Verify both manifests and score with `experiments.evaluation.willows_score`
using `--accents --harmonics` and the pinned Whisper setup from the inventory
scale study. Reuse the `reference-bracketed` clips, ranges and grids for
Secret Agent. Compute inter-word gaps from `turn_score.spans` and the matched
MFA word times. Use `paragraph_playback.quiet` at 30 dB below the strongest
20 ms window for the acoustic gap comparison.
