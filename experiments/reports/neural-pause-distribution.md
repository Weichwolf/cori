# Predicting a distribution of sentence pauses

The [streaming pause editor](neural-live-waveform-pauses.md) reduced gap
error on two books while retaining the parent's spoken PCM. Its context
head still assigned an over-one-second pause to a short full stop.
This study tests whether predicting a distribution of plausible pauses
and adding lexical continuity cues improves such decisions.

## Inventory and training

Use the prior four-book gap cache and exact Secret Agent inventory
alignments. Add 287 within-paragraph boundaries from Seacole chapters
1–14 with word tiers matching the transcript. The six books contribute
687, 25, 798, 657, 1,463 and 287 gaps respectively, 3,917 in total.
Exclude paragraph breaks and alignment gaps over 3.5 s. Among the fitting
observations 895 gaps are under 500 ms and 1,749 are at least 900 ms.

Use five folds grouped by whole chapter ID modulo five, a 32-unit
SiLU network, dropout .2, two seeds and AdamW at .004 with batches of
256. The point heads use smooth L1 with beta .10 in seconds. The
ordinal head predicts 27 duration bins spaced 80 ms apart. Its loss
is mean squared error between predicted cumulative probabilities and
the observed cumulative indicators at the bin edges. For each tested
quantile, interpolate within the crossing bin of the averaged CDF.
The extra text features record content-word repetition across the
boundary, nearby commas, and whether the next sentence starts with
a pronoun, connective, temporal cue, demonstrative or reply.

Select among 200, 400 and 800 updates per seed with pooled validation
MAE plus .15 times the mean absolute residual beyond 400 ms. Every
variant selected 800 updates. Define a false long as at least 900 ms
predicted for a gap under 500 ms. A missed long is a gap at least
900 ms predicted under 500 ms.

| Chapter-fold head | MAE, ms | Equal-book MAE, ms | P90 error, ms | False / missed long |
| --- | ---: | ---: | ---: | ---: |
| Point, previous inventory | 222.7 | 240.2 | 456.6 | 54 / 20 |
| Point, added Seacole | 222.4 | 241.5 | 452.2 | 48 / 26 |
| Ordinal, context only, median | 221.1 | 239.5 | 459.2 | 59 / 40 |
| Ordinal, lexical cues, median | 219.0 | 236.6 | 461.7 | 59 / 43 |
| Ordinal, lexical cues, 45th percentile | 220.4 | 233.7 | 463.5 | 43 / 59 |
| Ordinal, lexical cues, 40th percentile | 225.3 | 233.9 | 478.1 | 29 / 70 |

The ordinal model with lexical cues covers 48.6% of chapter-fold
observations between its predicted 25th and 75th percentiles. Its
interquartile range averages 354 ms. Lower quantiles exchange false
long pauses for missed long pauses. The best point and ordinal
configurations were refitted on all eligible alignments and tested on
the same acoustic parent. The four chapter-fold sweeps took about 45 s
on an RTX 3060 and used at most 69 MiB allocated GPU memory.

## Held playback

Select [12 Seacole paragraphs](../protocols/seacole-pause-distribution.json)
from chapters 16–19. Exclude paragraph indices from earlier Seacole
protocols. Among paragraphs of 55–200 words with at least three sentence
marks, take the three lowest hashes per chapter using
`pause-ordinal-v1:{chapter}:{index}`. Reuse the independent Scarlet
Letter and Secret Agent panels as replication checks. Freeze WAV,
control and gain files from text before resolving references. Compare
the previous streaming pause model, the augmented point head, the
ordinal median and the same ordinal CDF read at its 45th percentile.

Score 11 of 12 Seacole passages and 1,574 words. The locator missed an
endpoint for `719-026`. The two reused panels contribute 12 more
passages and 1,484 words after their existing reference exclusions.

| Metric, ms | Earlier live head | Added inventory, point | Ordinal median | Ordinal 45th percentile |
| --- | ---: | ---: | ---: | ---: |
| Seacole gap MAE, 43 gaps | 194.86 | 195.64 | 176.47 | 180.45 |
| Seacole quiet MAE | 194.42 | 193.49 | 181.86 | 190.70 |
| Scarlet Letter gap MAE, 26 gaps | 207.67 | 217.44 | 236.19 | 246.46 |
| Scarlet Letter quiet MAE | 239.23 | 244.62 | 263.08 | 273.08 |
| Secret Agent gap MAE, 41 gaps | 168.61 | 175.30 | 172.60 | 187.98 |
| Secret Agent quiet MAE | 174.15 | 175.12 | 175.61 | 192.20 |
| Pooled gap MAE, 110 gaps | 188.10 | 193.21 | 189.14 | 198.86 |

Relative to the earlier live head, the ordinal median changes equal
passage-weighted mean error by −13.7 ms on Seacole [−47.3, +19.1],
+34.8 ms on Scarlet Letter [+3.8, +66.9] and −8.8 ms on Secret Agent
[−27.1, +11.0]. The intervals come from 10,000 paired passage draws
with seed 621622. Each reader still has one false long across the
three panels. The ordinal median misses one long gap and the 45th
percentile misses two. The earlier live head has the lowest pooled error.

At the large Scarlet Letter error in `612-017`, the ordinal reading
shortens the 1,242 ms prediction to 1,138 ms against a 210 ms reference.
The ordinal estimate still exceeds the reference by 928 ms. It helps
most on Seacole at word 114 of `716-000`, from 1,428 to 1,149 ms
against 1,060 ms. Its largest Seacole regression is at word 130 of
`716-018`, from 1,242 to 1,138 ms against 1,320 ms. These two contrasting
Seacole examples are in the blind queue as short listening pairs.

All four outputs preserve the same spoken PCM, control and gain bytes
across 3,498 rendered words, including the omitted passages. On the
scored Seacole passages, median log-mel, F0 and word duration errors
are 5.317 dB, 93.6 cents and 20.7 ms for every reader. On CPU, a new
8.94 s prompt containing dialogue and a paragraph break produced
identical fragmented stdin and plain text WAV output. The first block
arrived before EOF in 3.65 s from cold start. The audio interface
omitted the rendered clip, so direct listening remains unverified.

## Reproduction

```bash
. local/env.sh
r=local/pause-distribution
sources=local/cori-speech/catalog-92/sources
mkdir -p "$r"
python -m training.fit.pause_distribution "$r/fit" \
    --base-gaps local/streamed-pauses/fit/train.json \
    --secret-inventory "$sources/secret-agent-v2/inventory" \
    --seacole-inventory "$sources/seacole/inventory" \
    --parent local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python - "$r/fit" <<'PY'
from pathlib import Path
import sys
import torch

folder = Path(sys.argv[1])
state = torch.load(folder/"ordinal.pt", weights_only=True, map_location="cpu")
torch.save(dict(state, waveform_turns=dict(state["waveform_turns"], quantile=.45)),
           folder/"lower.pt")
PY

p=experiments/protocols/seacole-pause-distribution.json
python -m experiments.evaluation.willows_panel "$sources/seacole/book.txt" "$r/seacole-frozen" \
    --edition seacole --protocol "$p" \
    --model current local/live-waveform-pauses/models/neural.pt \
    --model point "$r/fit/point.pt" --model ordinal "$r/fit/ordinal.pt" \
    --model lower "$r/fit/lower.pt"

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$sources/seacole" "$r/seacole-frozen" "$r/seacole-scored" \
    --edition seacole --protocol "$p" --gaps --whisper-model "$asr/small-en"
```

For [Scarlet Letter](../protocols/scarlet-letter-live-waveform-pauses.json)
and [Secret Agent](../protocols/secret-agent-vocos-band-anchor.json),
use the same four models and pass `--aligned-reference` pointing to
`local/live-waveform-pauses/scarlet-scored` or
`local/vocos-band-anchor/secret-scored` to the scorer.
