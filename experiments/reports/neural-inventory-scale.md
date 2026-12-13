# Acoustic decoder training with a larger inventory budget

The [300-update Secret Agent pilot](../../docs/corpus-expansion.md#recording-screen-and-secret-agent-pilot)
improved acoustic fit on its own book. Increasing the inventory from five
to ten chapters yielded mixed results. Repeat those arms for 2,400 updates to
test whether more optimization makes the larger inventory useful on another
book, at equal compute and with the deployed reader's text predictions fixed.

Keep the same parent reader, the same two seeds (573 and 574), AdamW at
0.00005 and a batch budget of 4,096 mel frames. Fit the prosody conditioning
projection, five acoustic residual blocks and mel output. Freeze the timing,
voicing, pitch and gain predictors. Each arm fits 1,138,640 parameters.
Training uses complete sentences or
contiguous punctuation-bounded clauses. The four-book arm supplies every
batch from the original inventory. The added-data arms draw every fourth
batch from The Secret Agent. The five-chapter subset contains
1.86 hours and the ten-chapter inventory contains 4.01 hours of usable
acoustic targets. Draw the same original batches at the same steps.

Use the endpoint at 2,400 updates for each arm. Compare it against the
original 300-update endpoints from the same arms. Record validation curves
on the same 24 fixed batches from the original inventory development split.

| Inventory | Inner mel at 300 | Inner mel at 1,200 | Inner mel at 2,400 | Seconds to 2,400 | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four books | .66556 / .66418 | .66179 / .65954 | .66118 / .66011 | 50.67 / 50.37 | 1,545 |
| Four books plus five chapters | .66537 / .66589 | .66074 / .65798 | .66162 / .65984 | 51.28 / 50.28 | 1,729 |
| Four books plus ten chapters | .66552 / .66598 | .66042 / .65757 | .65924 / .65993 | 54.38 / 55.63 | 1,941 |

The starting inner mel loss was .67603. Each cell lists seeds 573 and 574.
Timing includes validation and excludes loading the prepared corpus. The
RTX 3060 showed 84–88% GPU activity across eight short NVML samples during
one fit. The assembled batches contain 9,626 original fitting units and
311 validation units. The five- and ten-chapter mixes add 1,659 and 3,722
units respectively. Checkpoint comparison verified that only the three
trained components changed.

## Held development recordings

Select 16 [Scarlet Letter paragraphs](../protocols/scarlet-letter-inventory-scale.json)
from archive sections 7 and 25 by hashing eligible paragraph indices. The
panel contains 1,122 words of pinned text. Check that no twelve-word span is
in a fitting transcript. Freeze text-only controls, gains and Vocos WAVs
for the starting checkpoint and all twelve endpoints before opening the
reference recordings. The new panel is from a book excluded from every fit.
Re-score the earlier [Secret Agent panel](../protocols/secret-agent-development.json)
against its existing reference alignments as an in-domain comparison.

The [four modern passages](../protocols/modern-inventory-scale.json) exercise
sentence transitions, questions, contrastive stress and a quiet description.
They have no original recording for distance scoring.

### Scarlet Letter results

Thirteen of sixteen paragraphs passed text anchoring and alignment, covering
959 words, 5,546 shared voiced points and 2,190 shared strongly harmonic
points. One paragraph had an unresolved endpoint. Two had word-tier
mismatches. Word duration error was 24.74 ms across all readers. Each pair
of pooled medians lists seeds 573 and 574.

| Inventory and updates | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | ---: | ---: | ---: |
| Parent | 5.575 | 137.005 | 3.737 |
| Four books, 300 | 5.618 / 5.615 | 137.005 / 138.573 | 5.138 / 5.150 |
| Four books, 2,400 | 5.610 / 5.624 | 140.176 / 141.818 | 5.179 / 4.924 |
| Five added chapters, 300 | 5.447 / 5.504 | 138.573 / 136.747 | 5.297 / 5.339 |
| Five added chapters, 2,400 | 5.491 / 5.492 | 140.447 / 142.373 | 5.240 / 5.226 |
| Ten added chapters, 300 | 5.461 / 5.512 | 138.573 / 136.747 | 5.355 / 5.306 |
| Ten added chapters, 2,400 | 5.484 / 5.480 | 141.818 / 142.096 | 5.371 / 5.309 |

Average the two seeds within each passage before pairing arms. At 2,400
updates the ten-chapter arm reduces word mel error by .123 dB relative to
the four-book continuation. The descriptive 95% passage bootstrap interval
is [−.134, −.112] dB. Its difference from the five-chapter arm is −.003 dB
[−.008, +.002]. Increasing the ten-chapter budget from 300 to 2,400 lowers
the mean paired passage error by .012 dB [−.026, −.0003] and increases F0
error by 3.01 cents [+.40, +5.39]. At 2,400 updates the same arm lowers word
mel error by .097 dB [−.126, −.071] versus the parent and raises HNR error by
1.576 dB [+1.339, +1.848]. The intervals treat passages within each chapter
as independent.

### Secret Agent results and playback

Six passages cover 442 words, 2,379 shared voiced points and 896 shared
strongly harmonic points. The ten-chapter arm lowers mean passage mel error
by .035 dB [−.046, −.022] with the longer budget. At 2,400 updates its
difference from the five-chapter arm is −.003 dB [−.008, +.002]. Its
word mel medians are 5.558 and 5.574 dB, versus 5.669 dB for the parent.
Its F0 medians are 104.96 and 106.24 cents, versus 115.46 cents for the
parent. Its HNR median errors are 5.016 and 4.898 dB, versus 3.567 dB.

The added inventory improves word spectra across both books. Longer
training yields a small additional spectral gain in the ten-chapter arm.
The loss of harmonicity on both books and the higher F0 error on the
independent book make the endpoints comparison checkpoints. Keep the
existing reader as the deployed voice. The [periodicity follow-up](neural-inventory-periodicity.md)
combines the ten-chapter inventory with waveform supervision.

The four- and ten-chapter checkpoints both produced valid standalone
22.05 kHz mono WAVs on CPU. The modern comparisons were rendered in blinded,
level-matched pairs. Two original-first diagnostic comparisons isolate
`625-029`, the largest word mel gain, and `607-015`, the largest HNR
regression. Direct audio was unavailable to the reviewer in this session.

## Reproduction

Use the pinned aligned inventories and 300-update checkpoints from the
[Secret Agent pilot](../../docs/corpus-expansion.md#recording-screen-and-secret-agent-pilot).
Run these commands from the repository root.

```bash
. local/env.sh
r=local/corpus-scale
s=local/cori-speech/catalog-92/sources/secret-agent-v2
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
w=local/cori-speech/catalog-92/sources/wind-willows-v5
p=experiments/protocols/scarlet-letter-inventory-scale.json
mkdir -p "$r"
python -m experiments.neural.willows_trials "$r/four" --steps 2400
python -m experiments.neural.willows_trials "$r/five" --steps 2400 \
    --inventory "$s/inventory" --edition secret-agent --tracks 501 503 505 507 509
python -m experiments.neural.willows_trials "$r/ten" --steps 2400 \
    --inventory "$s/inventory" --edition secret-agent
models=(--model parent local/cori-speech/neural/neural.pt)
for seed in 573 574; do
    models+=(--model "four-short-$seed" "$w/four-book-baseline/$seed/neural.pt"
             --model "five-short-$seed" "$s/five-chapters/$seed/neural.pt"
             --model "ten-short-$seed" "$s/ten-chapters/$seed/neural.pt")
    for arm in four five ten; do models+=(--model "$arm-$seed" "$r/$arm/$seed/neural.pt"); done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" \
    --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 7 25
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/frozen" "$r/scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
```

For the in-domain check, run the same panel command on `"$s/book.txt"` with
`--edition secret-agent` and the default protocol. Verify its frozen manifest
before scoring against the clips, ranges and grids from `reference-bracketed`.
