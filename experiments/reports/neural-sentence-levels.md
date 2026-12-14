# Sentence levels in Cori + Vocos

Keep the CLI unchanged. Both contextual fits reduce the average error in every
passage. Their advantage over a simple cap is uncertain and some natural
emphasis disappears. The next test should target how the reader starts a new
sentence, including pitch, attack and articulation. Listen before offering
further comparisons to the listener.

## Inventory and frozen comparisons

Use the .35 anchor, seed 853. Preparation took 190 s. The four inventory
books supplied 360 passages from 84 tracks for fitting (397 sentence joins)
and 96 from eight disjoint tracks for selection (104 joins). This split
applies to the correction models. Measure RMS in 20 ms frames within 30 dB
of the loudest frame in each window. Compare signed changes in dB between
successive windows. Only sentence boundaries count. Carry the correction
through internal clauses and reset at paragraphs. The first window stays
fixed. Corrections are bounded to ±2 dB, so even the 1 dB cap can leave
larger jumps. The PCM safety limit of 32000 never bound on these panels.

Train four CUDA fits for 300 AdamW steps each with batches of 96.
The linear model uses the raw jump and previous correction. The 24-unit
network adds absolute levels, lengths, quotation and punctuation cues.
Select checkpoints by inventory validation MAE. Raw scored 1.845 dB.
Caps of 1, 2 and 3 dB scored 1.273, 1.476 and 1.666.

| Model and seed | 20 | 60 | 120 | 200 | 300 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear 1061 | 1.795 | 1.702 | 1.593 | 1.482 | 1.385 |
| Linear 1062 | 1.795 | 1.707 | 1.592 | 1.484 | 1.387 |
| Context 1061 | 1.641 | 1.264 | 1.252 | 1.250 | 1.246 |
| Context 1062 | 1.641 | 1.265 | 1.227 | 1.249 | 1.244 |

Freeze all variants from printed text. Verify hashes, PCM lengths and
aligned word sequences before measuring the same word spans in recordings.
The new Scarlet Letter panel includes a chapter split over tracks 601–603.
Reuse the two earlier panels as replications. All 26 passages matched.
The meter sees complete synthetic windows and first-to-last aligned words
in originals. Quiet tails, breaths and alignment error can affect this comparison.

| Signed jump MAE (dB) | Passages / joins | Parent | Cap | Linear 1061 / 1062 | Context 1061 / 1062 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scarlet Letter | 9 / 46 | 1.592 | 1.214 | 1.153 / 1.161 | 1.118 / 1.126 |
| Secret Agent | 9 / 41 | 1.961 | 1.383 | 1.391 / 1.396 | 1.269 / 1.270 |
| Seacole | 8 / 44 | 1.836 | 1.305 | 1.432 / 1.441 | 1.305 / 1.380 |

| All joins | MAE | Absolute median / p90 | Mean paired passage change vs parent (95% CI) |
| --- | ---: | ---: | ---: |
| Original | — | 0.881 / 2.380 | — |
| Parent | 1.790 | 1.372 / 4.061 | — |
| Cap | 1.297 | 1.000 / 1.757 | −0.481 [−0.643, −0.320] |
| Context 1061 | 1.228 | 0.706 / 2.044 | −0.553 [−0.697, −0.424] |
| Context 1062 | 1.256 | 0.715 / 1.987 | −0.537 [−0.695, −0.401] |

Bootstrap 10,000 paired passage samples with seed 1061. Passages share
chapters, so these intervals may be optimistic. Relative to the cap,
context changes MAE by −0.072 [−0.179, 0.033] and −0.056 [−0.178, 0.065].
For an exploratory subset of 21 original jumps of at least 2 dB, the
inventory winner (1062, step 120) gets the direction right only 10 times
versus 12 for the parent. Median absolute movement falls from 2.91 to
1.31 dB against 2.60 in the originals.

## Direct listening

I heard short 24 kHz copies, with one RMS adjustment per excerpt and
peak protection. I shuffled parent and context 1062 before listening,
then heard the original where available. These are subjective spot checks.

* Secret Agent 513-099, after “refrained”. I preferred the second
  (corrected) reading. “He disliked” still recedes, whereas the original
  comes forward (+2.91 dB versus −6.57 raw and −4.46 corrected).
  This is the largest residual. The original gives “trifles” more space.
* Seacole 718-013. The second (corrected) version holds up better at
  “For a few minutes”. Both sound softer and less animated than Cori
  stressing “absolutely rooted”. The direction is still reversed.
* Scarlet Letter 601-048. I preferred the second (parent). The original
  launches “At the instant” with a stronger attack and runs straight on.
  Both synthetic readings break the phrase with a conspicuous breath.
  The original rises 4.50 dB, the parent 3.53 and the correction 1.75.
* New microphone question. No clear preference. The words are clear,
  the question sounds tentative and the answer follows quickly. The voice
  resembles the reader but has a thin, airy edge. I heard no clicks or
  loops in these short checks. Timing and breath placement remain fixed.

The four listener votes concern the earlier pilot only. Both Cori pairs
were rejected on both sides. VITS received one constrained preference
and one double rejection. Listening back to both Cori pairs, I hear an
odd vowel in “expires” and a detached second instruction in “station”
with either gain setting. These votes cannot qualify the learned models.

A warm single-thread CPU run on an i5-10400 rendered 21.83 s in 3.63 s
plus 4.4 ms for measuring, predicting and applying gains. Repeating the
CPU freeze reproduced all files byte for byte. This measures full passage
processing with cached assets. Streaming startup remains untested here.

## Reproduction

Use fresh output paths and the previous study's aligned replication panels.

~~~sh
set -e
. local/env.sh
r=local/sentence-level-continuity
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.sentence_levels prepare "$parent" "$r/prepared"
python -m experiments.neural.sentence_levels fit "$r/prepared/inventory.json" "$r/fit"
for spec in 'scarlet scarlet-letter-v2 scarlet-letter scarlet-letter-sentence-level' 'secret secret-agent-v2 secret-agent secret-agent-vits-warm-timing' 'seacole seacole seacole seacole-vits-text-prior'
do
    read -r name book edition protocol <<< "$spec"
    python -m experiments.evaluation.sentence_levels freeze "local/cori-speech/catalog-92/sources/$book/book.txt" "experiments/protocols/$protocol.json" "$parent" "$r/fit" "$r/$name" --edition "$edition"
done
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.sentence_levels modern "$parent" "$r/fit" "$r/modern"
PYTHONPATH="$PWD/local/whisper-align/deps:$PWD" python - <<'PY'
from pathlib import Path
from experiments.evaluation.sentence_levels import panel, score, summarize
from experiments.evaluation.willows_score import references
r = Path("local/sentence-level-continuity")
source = Path("local/cori-speech/catalog-92/sources/scarlet-letter-v2")
data = panel(source/"book.txt", "scarlet-letter", Path("experiments/protocols/scarlet-letter-sentence-level.json"))
references(source, data, r/"reference", Path("local/whisper-align/small-en"), "scarlet-letter")
rows = score(r/"scarlet", r/"reference")
rows.update(score(r/"secret", Path("local/vits-warm-timing/secret-reference")))
rows.update(score(r/"seacole", Path("local/vits-text-prior/seacole-reference")))
for baseline in ("parent", "cap"):
    summarize(rows, ["parent", "cap", "w24-1061", "w24-1062"], baseline)
PY
~~~
