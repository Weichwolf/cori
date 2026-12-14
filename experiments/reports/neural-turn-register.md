# Pitch changes between dialogue and narration

Keep the parent. The internal gains for a separate pitch offset per
turn did not transfer consistently to independent recordings. Cori
sometimes speaks the character much lower than the narrator.

## Fitting

Use the six [inventory sources](neural-dialogue-range.md), now including
every eligible original clip without subsampling. Take complete sentences
or contiguous clause groups of 4–60 words containing both narration and
quotation. Restore typographic quotes before generating seed 853 Vocos
anchor controls. Freeze the word features, predicted half-word pitch
and scalar accent shifts from text before attaching pitch labels.

Exclude prior development tracks. Hold back inventory chapter numbers
congruent to 3 modulo 5 for selection and 2 for checking the new heads.
The parent has seen inventory chapters. Split at changes of quote state.
Require at least two paired half-words per turn with at least two voiced
frames per half on both clocks. Skip edges involving unsupported turns.

| Fold | Chapters | Units | Turns | Edges |
|---|---:|---:|---:|---:|
| Fit |62|608|1470|862|
| Select |17|113|282|169|
| Check |24|206|490|284|

Role uses quoted status, touch of sentence start and end, turn and
sentence lengths, quoted fraction and mean predicted pitch. Context adds
the average lexical, semantic and predicted word features for that turn.
Inputs number 7 and 854 respectively. Use one SiLU layer of width 16 or
48 with 25% dropout and zero-initialized tanh output up to ±277 cents.
Use full batches, AdamW .003, and minimize absolute half-word pitch error
averaged per turn plus half the absolute error of changes between adjacent
turn means. Select by the same cost, then average predictions over seeds.
The six RTX 3060 fits took .69–.84 s each excluding preparation.

| Model and seed | Selection cost at 10 / 25 / 50 / 100 / 200 / 400 steps in cents | Step |
|---|---|---:|
| Role 1111 |311.84 / 303.50 / 296.21 / 294.25 / 293.34 / 292.83|400|
| Role 1112 |311.77 / 304.41 / 296.94 / 294.39 / 293.61 / 292.85|400|
| Role 1113 |311.25 / 301.96 / 296.36 / 295.44 / 294.75 / 293.82|400|
| Context 1111 |298.02 / 287.83 / 286.70 / 298.45 / 308.50 / 312.36|50|
| Context 1112 |298.35 / 287.90 / 287.32 / 298.45 / 308.68 / 312.47|50|
| Context 1113 |297.81 / 287.67 / 287.30 / 298.12 / 310.81 / 315.69|50|

Internal check point / edge errors in cents were 202.7 / 214.1 for
the parent, 188.8 / 179.2 for Role and 191.0 / 182.0 for Context.
Mean changes for narration / quotes were −80 / −14 and −77 / −1 cents.
Only mixed sentences receive corrections. The learned timing is frozen.

## Reserved audio

Reserve [Scarlet Letter](../protocols/scarlet-letter-turn-register.json)
and [Secret Agent](../protocols/secret-agent-turn-register.json) paragraphs
by printed text. Freeze all three readers on both panels before alignment.
Three of six Scarlet passages and 16 of 18 Secret passages aligned.
Four endpoints could not be located and one passage had low anchor
coverage. For each within-sentence switch compare the signed difference
of median voiced pitches on either side using Praat autocorrelation at
85–520 Hz every 10 ms on word intervals. Require four voiced points
per side per reading. This waveform measure differs from the training
clock. Word spectra and shared voiced point errors use the existing
panel scorer.

| Panel | Model | Switch MAE (cents) | Median pitch error (cents) | Mel (dB) | Duration (ms) |
|---|---|---:|---:|---:|---:|
| Scarlet, 5 switches | Parent |358.5|215.5|6.081|36.27|
| | Role |304.1|195.3|6.146|36.27|
| | Context |279.9|174.2|6.097|36.27|
| Secret, 21 switches | Parent |244.8|163.1|5.638|24.44|
| | Role |273.1|163.1|5.606|24.44|
| | Context |276.9|154.5|5.623|24.44|

With equal passage weights, Secret switch MAE changed by +21.0 cents
for Role and +16.8 for Context. Paired 95% bootstrap intervals were
[−28.4, +68.0] and [−52.0, +92.8]. Scarlet has too few passages for
reliable inference. Its gains come from the two returns to narration.

## Listening and follow-up

I heard level-matched extracts around large improvements and failures.
In 618-001 Context brings “said Hester Prynne” closer to the narrator,
then jumps too high into “I hate the man”. The synthetic “sin” sounds
like “seen”. The alignment dictionary indeed lists the long vowel first.
In 622-027 Cori pauses and jumps up about 880 cents for the child.
All syntheses run straight into “Now thou art my mother indeed” with
little pitch change. There is no punctuation mark before the opening
quote. In 513-063 and 513-137 the corrections help “she murmured” but
the synthetic voice misses the high, distressed delivery preceding it.
In 511-115 Cori takes a low firm voice for “I wish to goodness” and
returns higher for “he growled huskily”. Both corrections exaggerate
the opposite direction. The synthetic voice is intelligible and has
some of Cori's vowel colour but sounds lighter and less differentiated.
Breaths around reporting phrases can sound too regular. No clear clicks
or loops in these excerpts.

I also heard shuffled, RMS-matched CPU readings of three new prompts
about a phone, a train timetable and a parcel. No consistent winner.
“He said” remains detached and the phone warning sounds spoken despite
“she whispered”. Pure narration produced identical PCM across all three.
Each corrected reader streamed 13.36 s in about 2.4 s on one CPU thread
with warm assets. No listener requests were created.

An exploratory fitting-fold check grouped adjacent pairs by an exclusive
“he” or “she” in the unquoted turn. Median quote minus narration pitch
for “she” was +541 cents recorded versus +45 predicted on 50 edges.
For “he” it was +63 versus +35 on 224. Cases cluster by book, multiple
edges can share a turn and pronouns need not identify a speaker. Test
attribution and surrounding words on fresh passages before drawing a
general conclusion. No model was fitted to the held audio.

## Reproduction

Use the local alignment environment and Whisper model or cached track
locators. The commands expect fresh output folders.

~~~bash
set -eu
. local/env.sh
r=local/turn-register
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.turn_register "$p" "$r"
python -m experiments.neural.turn_cues "$r"
for stage in freeze score; do
  for edition in scarlet-letter secret-agent; do
    src=local/cori-speech/catalog-92/sources/$edition-v2
    opts=(--edition "$edition" --protocol experiments/protocols/$edition-turn-register.json)
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/book.txt" "$r/$edition-frozen" "${opts[@]}" \
        --model parent "$p" --model role "$r/fit/role.pt" --model context "$r/fit/context.pt"
    else
      python -m experiments.evaluation.willows_score "$src" "$r/$edition-frozen" "$r/$edition-scored" \
        "${opts[@]}" --harmonics --whisper-model local/whisper-align/small-en
      python -m experiments.evaluation.turn_register "$r/$edition-frozen" "$r/$edition-scored"
    fi
  done
done
~~~
