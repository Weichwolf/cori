# Training on restored reporting phrases

Compare the earlier [Cue model](neural-turn-attribution.md) with
two matched retrainings. Six uses the corrected [catalogue dialogue
transcripts](neural-picture-dialogue.md) of Secret Agent and Seacole.
Seven adds The Moving Picture Girls. Keep the original four books'
recovered masks, 23 inputs, 16 hidden units, full batches, optimization,
step selection and seeds identical. The reader remains the seed 853 Vocos
anchor. The heads only move pitch within mixed sentences.

## Controls and fitting

Regenerate text controls before attaching recorded pitch. All 633 original
four-book units match the previous study. Of 221 Secret Agent units, 142
have changed word roles. Seacole retains 72 of 73 units, seven with role
changes. The frozen word features, pitch summaries and scalar accents
were identical for all 926 common units. The new book adds 277 units.

As before, exclude prior development chapters and all catalogue tracks
with remainder 3 modulo 5. Reserve remainder 2 for internal checks,
including four new chapters. Use remainder 3 of the original inventory
for selection. This keeps both evaluation sets common to Six and Seven.
The parent may have seen earlier inventory chapters.

| Fold | Chapters | Mixed units | Supported turns | Switches |
|---|---:|---:|---:|---:|
| Six fit |62|608|1470|862|
| Seven fit |74|826|1935|1109|
| Selection |17|113|282|169|
| Check |28|264|626|362|

Selection cost is mean turn pitch error plus half the mean switch
error in cents on the frozen half-word clock. Mean costs across seeds
1111–1113 follow. Every seed selected step 400. Trace later steps for
comparison only. RTX 3060 fits including the trace took 2.69–2.91 s
each after preparation.

| Model | 10 | 25 | 50 | 100 | 200 | 400 | 600 | 800 | 1200 | 1600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Six |311.90|300.24|288.15|281.78|277.86|271.87|270.24|269.82|269.08|269.61|
| Seven |311.99|301.33|289.48|283.74|278.27|273.54|272.47|271.43|270.22|269.66|

| Check point / switch MAE (cents) | Parent | Previous | Six | Seven |
|---|---:|---:|---:|---:|
| Earlier books, 283 switches |202.3 / 212.9|186.9 / 161.4|184.2 / 160.3|184.8 / 165.3|
| Moving Picture Girls, 79 switches |243.9 / 282.1|229.4 / 237.7|226.2 / 233.1|222.3 / 220.9|

## Independent playback

Preselect unused printed paragraphs for [Moving Picture Girls](../protocols/moving-pictures-restored-turns.json),
[Secret Agent](../protocols/secret-agent-restored-turns.json) and
[Scarlet Letter](../protocols/scarlet-letter-restored-turns.json).
Freeze all 192 readings before aligning any of the new passages. These
are new paragraphs within previously used development chapters. Measure
the absolute error of changes in median Praat F0 across a switch.
Use the earlier matched word and shared pitch point scoring protocol.

Seven Moving Picture Girls passages and three Scarlet Letter passages
failed text location or coverage. The remaining 38 passages contribute
47 switches. Results are ordered Parent / Previous / Six / Seven.

| Book | Switch MAE (cents) | Median log-mel (dB) | Median F0 error (cents) | Median word duration error (ms) |
|---|---|---|---|---:|
| Moving Picture Girls |468.5 / 311.4 / 307.3 / 282.9|5.877 / 5.863 / 5.874 / 5.872|203.9 / 182.4 / 187.3 / 182.4|25.42|
| Secret Agent |215.8 / 208.0 / 187.7 / 170.5|5.765 / 5.826 / 5.825 / 5.850|121.7 / 126.8 / 131.3 / 119.4|28.48|
| Scarlet Letter |339.0 / 323.9 / 316.5 / 321.7|5.839 / 5.849 / 5.823 / 5.842|159.3 / 161.2 / 162.8 / 157.5|26.10|

Average switches within passage before paired resampling. Changes in
cents with 95% percentile intervals from 10,000 passage draws follow.
Passages share chapters and the intervals are exploratory.

| Book | Six minus Previous | Seven minus Six | Seven minus Six, equal chapter weight |
|---|---:|---:|---:|
| Moving Picture Girls |−3.1 [−23.8, 17.6]|−31.7 [−57.3, −7.2]|−29.4 (4/5 improved)|
| Secret Agent |−20.3 [−28.6, −12.1]|−17.2 [−43.1, 8.2]|−18.2 (2/2 improved)|
| Scarlet Letter |−7.7 [−23.5, 5.4]|+6.8 [−26.6, 38.9]|−3.5 (3/9 improved)|

## Listening and decision

Listen at matched levels around the largest gain and loss of Seven
against Previous and the worst absolute Seven switch per book. These
comparisons were open and selected for diagnosis.

* Ruth in 824-036 sounds lighter on “It might be” with Seven. The
  drop into narration approaches the original (−352 vs −526 cents).
  The gap before “put in Ruth” is too short. “I will” in 823-057
  loses the original downward change. Alice's breath and bright
  “Excuse me” in 821-039 become a flat restart (−10 vs +613 cents).
* The Professor in 515-021 has more contrast with Seven but the delivery
  drags. 513-088 compresses the silence after “He gave it to me”.
  Ossipon's forceful “You be damned” in 515-017 sounds tentative and
  the pitch change has the wrong sign (−146 vs +221 cents).
* 605-013 has some lift on “do not let her hear you” but little of
  the original airy urgency. In 617-025 and 611-005 “answered” sounds
  like “and said”. Pearl's childlike call collapses into an adult
  reading (−282 vs −1141 cents on the return to narration). Check
  tracking at this extreme before interpreting the full magnitude.

In a separate shuffled, level-matched CPU comparison on new sentences,
“My keys are still inside” rose more with “she said” than “he said”.
After a long pause “Call the caretaker” sounded reset. The last two
seconds correlated above .9999999 with the parent for both versions.
“Is the next train,” she asked, “running on time?” sounded detached
with the brighter settings. Differences on “The screen is frozen,”
replied her father, were small. “You can borrow mine,” her mother
whispered, stayed voiced even in the brighter Seven reading. A neutral
sixth control was identical across arms. Previous, Six and Seven took
3.95, 4.03 and 3.98 s for 22.51 s of audio on one warm CPU thread.

The voice is recognisable in narration but more uniform and less
breathy than Cori. No obvious clicks or loops in these samples. I
could not reliably prefer either new fit. Keep the CLI unchanged.

## Continuation evidence

On catalogue fitting chapters only, require exact clause coverage,
adjacent clocks, a sentence terminator and two or more quoted words
with at least eight voiced speech frames on each side. Within a
continuous quotation, 434 pairs (164 Secret Agent, 11 Seacole, 259
Moving Picture Girls) have a median absolute pitch change of 147.0
cents and pooled correlation .527. Across paragraphs the 106 pairs
(21, 6, 79) give 309.1 cents and −.063. These descriptive groups do
not identify speakers. Test carrying a text-predicted pitch offset
within a quotation and clearing it at paragraph boundaries.

## Reproduction

Use the earlier Cue checkpoint, corrected inventories and alignment
environment. Complete the first loop before scoring any edition.

```bash
. local/env.sh
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
r=local/restored-turns
prev=local/turn-attribution/fit/cue.pt
src=local/cori-speech/catalog-92/sources
python -m experiments.neural.restored_turns prepare "$p" "$r"
python -m experiments.neural.restored_turns fit "$p" "$r" --previous "$prev"
for stage in freeze score; do
  for e in moving-pictures secret-agent scarlet-letter; do
    b=$e-v2
    if [[ $e == moving-pictures ]]; then b=$e; fi
    opts=(--edition "$e" --protocol "experiments/protocols/$e-restored-turns.json")
    f=$r/$e-frozen
    o=$r/$e-scored
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/$b/book.txt" "$f" "${opts[@]}" \
        --model parent "$p" --model previous "$prev" --model six "$r/six/cue.pt" --model seven "$r/seven/cue.pt" || exit 1
    else
      python -m experiments.evaluation.willows_score "$src/$b" "$f" "$o" "${opts[@]}" \
        --harmonics --whisper-model local/whisper-align/small-en
      python -m experiments.evaluation.turn_register "$f" "$o"
      python -m experiments.evaluation.turn_attribution "$f" "$o"
    fi
  done
done
python -m experiments.evaluation.restored_turns "$r"
python -m experiments.neural.quote_continuity "$src"
```

The run reused cached isolated word locations from the preceding
studies during scoring only.
