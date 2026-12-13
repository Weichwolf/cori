# Acoustic groups and reporting verbs

Keep Inverted as the default. Direct is worth testing further on
projected speech. A stronger pitch shift helps some shouts but damages
other calls. No scoped quiet attributions were available for calibration.

## Training inventory

Split contiguous complete clauses into sentence turns using the restored
quote masks. Require twelve vowel frames and six with measured pitch.
This excludes some very short or unvoiced phrases, potentially including
whispers. Of 10,554 eligible turns reserve training tracks with number
modulo five equal to two for architecture selection (2,104 turns including
637 quotes). Development chapters and locked excerpts are excluded
throughout. All four occurrences of “whispered” in the training clauses
describe events without adjoining direct speech.

Measure median vowel pitch, 10 ms energy, 2–6 kHz versus 100–1000 Hz
balance and peak normalized autocorrelation on 40 ms windows. Subtract
each chapter median and scale by 180 cents, 2.5 dB, 3 dB and .024.
Chapter medians define the target only. Fit six centres on 8,450 turns
clipped at three units. Use Euclidean distance, 40 iterations, six random
starts and seed 750. The nearest measured examples were heard individually.

| Turns | Pitch cents | Energy dB | Balance dB | Periodicity | Example |
|---:|---:|---:|---:|---:|---|
| 2202 | 46 | .67 | −1.73 | .0069 | 215-0012, tripod |
| 2754 | 23 | .19 | 1.08 | −.0023 | 346-0018, collar |
| 1578 | −130 | −1.52 | −.93 | .0025 | 14-0032, peaks |
| 693 | 351 | 1.46 | 1.29 | −.0017 | 26-0100, distress |
| 728 | 0 | −.41 | 1.39 | −.0422 | 105-0033, fate |
| 495 | −270 | −5.71 | 1.36 | −.0215 | 213-0048, quietly |

The high example sounds light and reassuring. The low quiet example
“I said, quietly” has audible voicing. None of these groups identifies
an emotion unambiguously. “Collar” has several changes of pace inside
one turn. “Fate” cuts off at a quote boundary.

## Neural screen

Use frozen layer-eight BERT on the marked turn with up to ten tokens per
side inside a paragraph. Double quotes mark the focus even in narration.
Pool the focus and optionally the remaining context separately, scaled
by .1. Structural inputs include an inline single-word quote flag
(16 observed). Add eight reporting group flags for the lexical models.
Compare direct smooth L1 regression (beta .4) with cross-entropy for the
nearest group followed by the probability-weighted mean of centres.
One SiLU hidden layer, dropout .3, AdamW .006, gradient norm limit one,
full batches, seeds 751–754. Choose the step by four-model ensemble
mean normalized absolute error. Four RTX 3060 fits took .81–1.63 s per
configuration, 479 MiB peak in the screen including BERT probes.
40 screening fits, eight playback refits and 20 chapter-fold fits.

| Features | Width | Direct error (step) | Group error (step) |
|---|---:|---:|---:|
| Structure | 48 | .5422 (200) | .5462 (200) |
| Add reporting groups | 48 | .5404 (200) | .5451 (200) |
| Add contextual turn | 48 | .5206 (40) | .5302 (100) |
| Also pool context | 48 | .5215 (40) | .5303 (100) |
| Also pool context | 192 | .5237 (40) | .5316 (40) |

At steps 0/5/15/40/100/200 the selected Direct curve was
.5791/.5540/.5296/.5206/.5239/.5314 and Groups reached
.5791/.5837/.5555/.5385/.5302/.5342. Direct scored .6818 on quotes
against .7132 for structure alone. For “Get out now!” followed by “she
shouted” in the charger passage, Direct predicts +123 cents and +1.57 dB
relative to “said”. For “whispered” it predicts +52 cents and +.31 dB,
while Groups predicts −131 cents and −.54 dB. The direction is uncertain.

## Synthesis

Apply the difference between the observed reporting verb in the text
and “said” only to the preceding quote. Use uniform register and spectral
balance through the neural reader, clipped to 150 cents and 3 dB, and
smooth gain on speech capped at ±3 dB. Periodicity is auxiliary. Boost
multiplies the bounded pitch change by 2.5. No correction crosses a
paragraph break. The local pattern can mistake an action for attribution.
Streaming may release a sentence before its reporting verb arrives.

Freeze controls and waveforms from text for each panel before scoring
against the training recordings. Use the [delivery measures](neural-delivery.md).
The initial eight calls from fold two had early/late register errors
of 463/480 cents for Inverted, 331/379 for Direct and 374/385 for Groups.
Rerun Direct and Boost on all five chapter folds. The base reader knows
this inventory and the screen used fold two for selection. The first
eight cases are included below. This is exploratory evidence.

| 39 calls, 23 chapters | Early / late cents | Balance dB | Relative level dB |
|---|---:|---:|---:|
| Inverted | 334 / 266 | 2.94 | 2.71 |
| Direct | 303 / 228 | 2.76 | 2.06 |
| Boost | 333 / 276 | 2.72 | 2.22 |

Direct minus Inverted 95% chapter bootstrap intervals span −79 to +3
cents for average early/late error and −1.36 to +.21 dB for level
(10,000 draws, seed 755). For eight “shouted” calls pitch error was
463/373/269 cents across readers. For 22 “cried” calls it was 276/258/321
and for seven “exclaimed” calls 181/149/258. One each used “screamed”
and “yelled”. No quiet examples matched. Fold two was unusually favourable.

I heard the eight original comparisons and inspected the largest gain
and regression after boosting. Level-matched panels begin with Cori.
“I wish” lifts more convincingly but misses the final accent. “Way”
in 216-0125 becomes too high and thin. “Get under water” still lacks
force and the pause before “unheeded” is too short. “What's the matter”
needs a lift on “matter” rather than a higher start. “To the right” has
a much quicker attack in the original.

For eight new prompts with paired verbs, my anonymous votes in a–h
order were 212-2212 for Direct (3 wins, 4 losses, 1 tie) and 11-2-22-
for Groups (3 wins, 2 losses, 3 ties). Boost won five first comparisons
with three ties on the same prompts. Three decisive reversals agreed.
I also reported differences on three of four identical controls, so the
apparent preference is weak evidence. No convincing whisper emerged.
CPU Boost full and streamed playback were clear. The stream paused
longer and lost some lift. I heard no obvious clicks or loops.

## Reproduction

Use fresh local output paths. The optional Boost checkpoint shares
Direct weights. Only the pitch gain changes.

```bash
. local/env.sh
p=local/modes-replay
w=local/cori-speech
mkdir -p "$p/new"
python -m experiments.neural.register_data "$p/data.json"
python -m experiments.neural.register_features "$p"
python -m experiments.neural.register_trials "$p"
python -m experiments.neural.register_render "$p"
python -m experiments.neural.register_score "$p"
python -m experiments.neural.register_folds "$p"
for m in "$w/inverted" "$p/direct" "$p/groups" "$p/boost"; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-modes.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p"/new/{inverted,direct}/attention "$p/blind-direct" --seed 9168371475100266484
python -m experiments.evaluation.listening_pairs "$p"/new/{inverted,groups}/attention "$p/blind-groups" --seed 1616065755201164977
python -m experiments.neural.repeat_pairs "$p/boostblind" --models "$p"/new/{inverted,boost}/attention --seed 17216789097602504138
python -m experiments.neural.repeat_pairs "$p/boostblind" --votes=--21-212112-1-22
t='“Get out now!” she shouted.'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/boost" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/boost" -o "$p/stream.wav"
```
