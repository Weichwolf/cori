# Timing a period before quoted speech

The [continuation study](neural-quote-carry.md) found a uniform 778 ms
gap. Restrict the existing [turn predictor](neural-turns.md) to periods
followed by a quoted word within the paragraph. Compare against the
Carry reader, including its unchanged word accents and turn offsets.
All new controls are opt-in. Keep the installed reader unchanged.

## Fit and selection

Lock 44 new printed paragraphs in three development books at 5c17421.
Fit on exact clause sequences with adjacent frame and phone indices
from the three corrected catalogue inventories. Use the same aligned
speech gap as in the previous diagnostic. Split by track modulo five.
Reserve remainder 3 for selection (198 gaps) and 2 for checks (191).
The 559 remaining gaps have quartiles 430, 530 and 680 ms. On the
check split a 778 ms constant gives 253.8 ms MAE and the training
median gives 157.9 ms.

Use full batches, AdamW at .004, smooth L1 with beta .10 seconds,
gradient norm limit 1 and seeds 1211–1213. A single hidden layer
uses SiLU and 20% dropout. Average predictions over seeds before
clamping and selecting by lowest selection MAE. Each RTX 3060 run
took about one second for 800 steps after loading. A repeat gave
the same displayed curves.

| Inputs / width | Selection MAE in ms at 10, 25, 50, 100, 200, 400, 800 | Step | Check MAE |
|---|---|---:|---:|
| Context / 8 |259.3, 175.2, 161.5, 155.8, 153.0, 153.9, 155.7|200|142.6|
| Context / 32 |181.3, 176.3, 160.0, 154.6, 153.5, 156.4, 158.5|200|143.0|
| Context plus lexical cohesion / 32 |198.4, 150.1, 151.0, 151.0, 151.5, 154.5, 160.7|25|146.7|

Keep the selection winner with lexical overlap and connective cues for
playback. The smaller network did slightly better on the check split.

## Frozen playback

Freeze all 176 readings before opening references. Development chapters
overlap earlier panels. Nine text endpoints could not be located and
one reference word alignment differed. The 34 remaining paragraphs
contain 52 eligible periods. Compare in this order.

1. Baseline is the Carry reader.
2. Fixed requests 530 ms, usually 534 ms on the frame clock.
3. Context uses the selected predictor in the acoustic controls.
4. Splice applies the Context gap lengths to baseline PCM with a short
   crossfade. All non-silence frames in all 44 passages have identical
   PCM to baseline. This offline control can edit breath sounds in gaps.

Fixed and Context preallocate the tail when a complete successor is
already buffered. Two eligible gaps retained the floor. The next
window was unavailable after the unfinished dash passage 822-026 and
at a spaced ellipsis in 513-144. Include both in the results.

| Book | Gaps | Aligned gap MAE ms | Quiet MAE ms |
|---|---:|---|---|
| Moving Picture Girls |27|324.5 / 128.1 / 103.7 / 103.7|327.4 / 145.9 / 125.2 / 119.3|
| Secret Agent |15|220.1 / 214.8 / 192.0 / 192.0|210.7 / 217.3 / 198.7 / 208.0|
| Scarlet Letter |10|180.9 / 319.6 / 336.9 / 336.9|184.0 / 328.0 / 352.0 / 356.0|
| All |52|266.8 / 189.9 / 174.0 / 174.0|266.2 / 201.5 / 190.0 / 190.4|
| Preceding word quoted |33|274.8 / 152.6 / 126.8 / 126.8|273.3 / 164.8 / 143.0 / 143.0|
| Preceding word unquoted |19|252.8 / 254.7 / 256.0 / 256.0|253.7 / 265.3 / 271.6 / 272.6|

Quiet denotes the longest run of 20 ms windows 30 dB below peak
power near the gap. Weighting passages equally, Context changes gap
MAE by −68.1 ms against baseline (95% bootstrap interval −144.9 to
+11.7) and −8.5 against Fixed (−27.3 to +10.1). For quoted words on
both sides the corresponding changes are −140.4 (−215.5 to −59.2)
and −20.8 (−44.7 to +2.9). The 10,000 passage draws ignore chapter
dependence. Voice context and edition are confounded.

| Book | Median word log-mel dB | Median pitch error cents | Word duration error ms |
|---|---|---|---:|
| Moving Picture Girls |5.872 / 5.877 / 5.849 / 5.872|226.1 / 228.1 / 234.0 / 226.1|26.10|
| Secret Agent |5.762 / 5.767 / 5.739 / 5.762|189.9 / 206.3 / 203.9 / 189.9|24.71|
| Scarlet Letter |5.818 / 5.803 / 5.799 / 5.818|189.9 / 195.7 / 195.7 / 189.9|27.42|

## Listening and CPU streaming

I listened to matched reference and synthesis around the largest
improvement, regression and remaining quiet error per edition. These
were open comparisons. Ruth's “You go right on” (824-057) follows
more naturally with Context and Splice. The pitch still lacks the
original lift. After “millionaires” (821-004) the pause now sounds
short. In 822-026 the long break and missing audible inhale are striking.
“You couldn't kill a fly” (515-018) comes in more promptly but lacks
the original firmness. The protest in 513-043 loses stress on “am”
and feels rushed. Verloc's “Eh?” in 511-055 needs a longer hesitation.
In 609-023 “I have no heavenly father” enters at a convincing time but
the child voice is too adult. 619-022 loses the mother's pause and
607-006 cuts a dramatic silence from 1.2 s to about half a second.
The voice remains recognisable in narration. I heard no clear clicks,
abrupt breath cuts or loops in these extracts.

In shuffled modern CPU playback I preferred the shorter versions of
“Call the caretaker” and the train dialogue. The longer breaks made
the latter sound like a list. For “Keep walking” both Fixed and the
shorter waveform edit sounded plausible. The fully voiced whisper
remains a problem. I could not reliably rank acoustic against waveform
editing. Six prompts took 6.67 / 5.11 / 5.22 / 5.41 s on one thread
for 29.42 / 28.20 / 27.71 / 27.71 s of output including warm-up in
fixed order. The fourth CPU reader uses the existing online waveform
editor, which emits six decay frames before holding the rest of a tail.
Its splice position can differ from the offline control.

Byte-at-a-time input lost the shorter durations on all three dialogue
prompts with both buffered readers. Online waveform editing reproduced
whole-input PCM on all six. Paragraph, narration and plain-text controls
matched baseline exactly. The strongest next test is a streaming edit
limited to continuous quotations, with explicit checks for audible
breath damage and changes of speaker on fresh texts.

## Reproduction

Use the earlier Carry checkpoint and catalogue alignment environment.
Scoring here reused cached isolated word locations. The final Scarlet
Letter score resumed from the completed alignment grids after the shell
exited. The commands below run both stages together.

```bash
set -e
. local/env.sh
r=local/quoted-periods
p=local/quote-carry/carry.pt
src=local/cori-speech/catalog-92/sources
python -m experiments.neural.quoted_periods "$src" "$p" "$r"
for stage in freeze score; do
  for e in moving-pictures secret-agent scarlet-letter; do
    b=$e-v2
    if [[ $e == moving-pictures ]]; then b=$e; fi
    opts=(--edition "$e" --protocol "experiments/protocols/$e-quoted-periods.json")
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/$b/book.txt" "$r/$e-frozen" "${opts[@]}" \
        --model baseline "$p" --model fixed "$r/fixed.pt" --model context "$r/context.pt" \
        --retime splice baseline context
    else
      python -m experiments.evaluation.willows_score "$src/$b" "$r/$e-frozen" "$r/$e-scored" \
        "${opts[@]}" --gaps --harmonics --whisper-model local/whisper-align/small-en
    fi
  done
done
python -m experiments.evaluation.quoted_periods "$r"
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.period_stream "$p" "$r"
```
