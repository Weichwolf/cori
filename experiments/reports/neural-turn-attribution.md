# Using the reporting phrase to predict a speaker change

Follow the [turn register study](neural-turn-register.md) with freshly
computed seed 853 parent controls after the [dictionary update](neural-reader-ties.md).
The earlier model saw the features of the current turn. This comparison
also gives direct speech access to the unquoted words next to it.

## Matched fits

Use the same 608 / 113 / 206 complete mixed inventory units and the same
chapter exclusions, labels, optimization and loss as the preceding study.
The parent has seen inventory chapters. Replicate Role with 7 inputs.
Cue uses 23 inputs. Add eight indicators for reporting words and their
interactions with being in direct speech. The indicators cover “she”,
“he”, two groups of family terms and titles, neutral speech verbs,
questions, subdued delivery and raised voices. For a quote use the union
of both immediately adjacent narrative turns within its sentence. For
narration use its own words. Report adds the mean of the corresponding
847-dimensional frozen word features, giving equal weight to each
adjacent reporting turn. The model has no explicit character identities.

Role and Cue use 16 hidden units, Report 48. Use three seeds 1111–1113
and select by validation cost up to step 400. The nine full-batch fits
took .68–.82 s each on the RTX 3060 after preparation. Each table cell
is the mean across seeds in cents. Cost adds half the absolute error
of changes in mean pitch to mean turn error.

| Model | 10 | 25 | 50 | 100 | 200 | 400 | Selected for all seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Role |311.62|303.29|296.51|294.70|293.90|293.17|400|
| Cue |311.97|300.60|287.30|280.56|278.21|274.55|400|
| Report |311.57|290.16|286.34|289.78|292.08|300.49|50|

The validation trace for Cue continued to 600, 800, 1200 and 1600
steps, reaching 273.26, 272.56, 271.35 and 272.12. Keep the original
400-step selection for evaluation. Replaying the nine fits reproduced
all selected weights exactly. Internal check point / change MAEs in
cents were 202.7 / 214.1 for Parent, 188.8 / 179.2 for Role,
186.8 / 159.8 for Cue and 186.0 / 165.9 for Report.

## Independent passages

Reserve previously unused printed paragraphs in [The Scarlet Letter](../protocols/scarlet-letter-turn-attribution.json)
and [The Secret Agent](../protocols/secret-agent-turn-attribution.json).
Freeze all four readings and controls for both books before accessing
references. Compare Praat median pitch changes across the switch, using
the same voiced support rules as the preceding study. Each MAE weights
switches equally. Pitch and mel columns are medians across shared voiced
points and words respectively. Durations were unchanged across arms.

| Book | Model | Switch MAE (cents) | Pitch (cents) | Mel (dB) | Duration (ms) |
|---|---|---:|---:|---:|---:|
| Scarlet | Parent |162.3|138.6|5.728|26.01|
| | Role |203.1|138.6|5.730|26.01|
| | Cue |188.1|145.6|5.731|26.01|
| | Report |174.4|146.4|5.725|26.01|
| Secret | Parent |285.8|144.4|5.682|22.04|
| | Role |297.2|145.2|5.655|22.04|
| | Cue |242.8|136.7|5.650|22.04|
| | Report |281.5|146.4|5.669|22.04|

Scarlet contributed 37 switches across 25 of 36 passages, with six weak
anchors, four missing endpoints and one word alignment mismatch. Secret
contributed 17 switches across 16 of 17 passages, with one missing
endpoint. Secret scoring was interrupted after alignment and rerun from
the verified frozen render and saved grids. Equal-weight passage changes
in Cue switch MAE versus Parent were +2.5 cents in Scarlet and −47.3 in
Secret. The paired 95% bootstrap intervals span −62.7 to +69.5 and
−121.0 to +14.4. The two books differ in how often the models help.

| Adjacent narrator words | Scarlet switches | Parent / Cue MAE | Secret switches | Parent / Cue MAE |
|---|---:|---:|---:|---:|
| She or related terms only |5|515.9 / 397.6|3|583.5 / 305.1|
| He or related terms only |18|90.1 / 115.2|7|201.1 / 215.2|
| Neither |14|128.8 / 207.1|5|186.8 / 234.5|
| Both |0|—|2|383.5 / 266.7|

This breakdown uses the adjacent unquoted side of each switch. A quotation
between two reporting turns can get cues from both during inference.
Words do not reliably identify the speaker. The eight switches with
only the first group are especially sparse. In the fitting fold, unquoted
text contained 41 occurrences of “she”, 184 of “he”, just one occurrence
of “asked” or “inquired” and four occurrences of the soft delivery cues.
With little support for many reporting verbs, keep the heads experimental.

## Listening

I heard active-level matched clips near the strongest improvements and
failures. In 619-006 the higher re-entry on “and catch the sunshine”
helps, but Cori's pause before it is longer and her next sentence
continues earlier. “Answered” sounds like “and said” in the synthesis.
In 617-008 Cue makes “asked the physician” unnaturally low. In 513-082
the much brighter “But I have” helps, though the following “I have the
money” immediately loses that voice and the intervening pause feels long.
In 515-020 the synthetic “And so” misses the firm emphasis and the
following name sounds different. In 513-196 all versions rush past the
change into “I will live all my days for you, Tom!” and lose the
emotional rise. Timbre is recognizable in neutral passages but lacks
the character changes and breath dynamics of the original. No clicks
or repeated loops stood out in these clips.

I heard shuffled, RMS-matched readings of six new CPU prompts.
“The last bus has gone” with “she said” sounded brighter in one version
than with “he said”. Preferences were less clear for “We can try again
tomorrow” after “Her mother replied”. The “Wait” and “Turn the lights
off” prompts remain plainly spoken despite explicit whispering and
shouting. The small changes for the two “he” prompts were difficult to
rank. Two blind pairs were queued for a second listener on the bus and
mother prompts. No human preference is assumed. Each fitted model
streamed 19.09 s of audio in 3.44–3.54 s on one warm CPU thread.

## Reproduction

Use the alignment environment and the original inventory roots described
in the preceding study. The panel scorer accepts the local Whisper
locator or its cached track timestamps.

~~~bash
set -eu
. local/env.sh
r=local/turn-attribution
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.turn_register "$p" "$r" --attribution
for stage in freeze score; do
  for edition in scarlet-letter secret-agent; do
    src=local/cori-speech/catalog-92/sources/$edition-v2
    opts=(--edition "$edition" --protocol experiments/protocols/$edition-turn-attribution.json)
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/book.txt" "$r/$edition-frozen" "${opts[@]}" \
        --model parent "$p" --model role "$r/fit/role.pt" --model cue "$r/fit/cue.pt" --model report "$r/fit/report.pt"
    else
      python -m experiments.evaluation.willows_score "$src" "$r/$edition-frozen" "$r/$edition-scored" \
        "${opts[@]}" --harmonics --whisper-model local/whisper-align/small-en
      python -m experiments.evaluation.turn_register "$r/$edition-frozen" "$r/$edition-scored"
      python -m experiments.evaluation.turn_attribution "$r/$edition-frozen" "$r/$edition-scored"
    fi
  done
done
~~~
