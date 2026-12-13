# Neural readings at quotation boundaries

Keep Attribution as the default. A smaller pitch error on returning to narration
did not translate into a consistent listening preference. In particular, the
reporting voice still sounds too loud and the emotional range remains narrow.

## Repairing the inventory

Listening to validation passage 211-0032-178 exposed an alignment error.
ASCII conversion had fused “out—simply” into one token. The reference began
in the preceding repetition. Comparing book text with inventory offsets found
252 lost separators in 202 clips, excluding the elision D—n. Realign training
and validation separately, expanding numbers and supplementing the local UK
dictionary. Keep a replacement only if it yields complete aligned units and
retains at least the previous word count. Five training clips reverted to their
original labels (224-0106, 209-0022, 224-0149, 224-0148, 224-0054).

| Split | Replaced clips | Complete units before → after | Words before → after |
|---|---:|---:|---:|
| Training | 189 | 21,036 → 21,545 | 146,703 → 149,787 |
| Validation | 8 | 687 → 708 | 5,032 → 5,166 |

Spaces alone recovered 3,047 training words. Restoring the break as a comma,
as in the CLI, recovered 3,084. The corrected 211-0032-11 starts at “They
wiped us out” and takes a beat before repeating it. The reading is still fast.
Use this separate inventory for subsequent trials. Preserve the original for
replication. Of 6,056 eligible clips, 21 needed new mel files. Loading all
4,489,875 frames on CUDA verified finite mel targets and the same 51-symbol
vocabulary as the selected model. The base TTS weights remain unchanged.

## GPU screen

Freeze the parent predictions. Train a residual convolution on the two words
on each side of a switch, including across sentence boundaries in a passage.
Position uses boundary direction, distance, quote state and parent predictions.
Word adds lexical features. Semantic also adds 768 contextual features.
Optimize smooth L1 on half-word log pitch and twice the log duration loss,
plus the corresponding differences across each boundary. Compare contrast
weights 0, 1 and 3. Use AdamW at 0.0008, clip gradients at 1, and select the
four-seed ensemble epoch by the sum of the four validation columns below.
Each 24-epoch fit took about one second after feature preparation.

Initial screen on 770 training and 30 validation passages, with 54 validation
switches. These are control predictions from the earlier cached features.
Pitch errors are in cents, pace is 100 times absolute error in the log duration
ratio of adjacent words. The last two columns measure local word errors.

| Model | Parameters per fit | Epoch | Jump | Pace | Half-word pitch | Duration ms |
|---|---:|---:|---:|---:|---:|---:|
| Parent | — | — | 261.14 | 18.77 | 213.85 | 35.03 |
| Position | 2,043 | 24 | 226.61 | 19.55 | 217.41 | 34.20 |
| Word | 11,091 | 24 | 230.84 | 18.99 | 214.44 | 34.25 |
| Semantic | 67,011 | 8 | 228.94 | 18.75 | 211.20 | 33.95 |
| Word, weight 0 | 11,091 | 8 | 236.81 | 19.08 | 209.63 | 34.45 |
| Word, weight 3 | 11,091 | 24 | 231.39 | 19.04 | 215.44 | 34.46 |

Four further seeds reproduced Position and Semantic jump errors of 227.10
and 228.62 cents. In the original waveform comparison, 52 paired voiced
switches gave 282.13, 236.04 and 253.90 cents for Parent, Position and
Semantic. Each candidate won 6 of 12 blind comparisons on new text.

## Corrected inventory

Refit both finalists from fresh predictions on 786 training passages
(750 entries, 746 exits). This brings the total to 36 fits. Freeze text,
controls and audio for all 30 validation passages before loading reference
targets for waveform scoring. Measure Praat pitch on the predicted and
reference word clocks separately. Pace uses the control clock. Of 55
switches, 53 supplied paired pitch observations.

| Model | Enter (26) | Exit (27) | Overall cents | Paired 95% interval for change | Pace (55) | Fresh blind wins |
|---|---:|---:|---:|---:|---:|---:|
| Attribution | 244.28 | 321.23 | 283.48 | — | 18.85 | — |
| Position | 237.98 | 246.68 | 242.41 | −76.89 to −5.50 | 19.22 | 5/12 |
| Semantic | 267.74 | 227.75 | 247.37 | −79.62 to 8.41 | 18.43 | 6/12 |

Resample whole passages 10,000 times with seed 463. These intervals are
exploratory because validation passages were reused for selection. Pitch
tracking can also exaggerate jumps. Blind comparisons were level matched,
with one listener. “Are you quite sure?” benefited, but “Oh no” lacked
urgency. The intimate “he said” in 326-0005-6 and the long pause before
“They raised him up” were poorly reproduced. Standalone CPU playback of
“Who told you that?” was clear. Test relative intensity and pause length
alongside pitch before spending more compute on these predictors.

## Reproduction

Use the existing four-book inventory, local MFA models and Attribution.
Run in fresh output directories. The historical screen used cached parent
features predating later pronunciation fixes. Rebuilding them can change scores.

```bash
w=local/cori-speech
python -m training.fit.transition_trials "$w/switchA"
python -m training.fit.transition_trials "$w/switchB" --seeds 467 468 469 470 --modes position semantic
python -m training.corpus.inventory_joins "$w/joins" "$MFA_ROOT_DIR/pretrained_models"
python -m training.corpus.joined_inventory "$w/joins" "$w/dash-joins" --breaks
python -m training.corpus.overlay_mels "$w/dash-joins"
python -m training.fit.transition_trials "$w/switchDash" --inventory "$w/dash-joins" --modes position semantic
python -m experiments.neural.transition_playback local/switch-final "$w"/{attribution,switchDash/position,switchDash/semantic} --inventory "$w/dash-joins"
for n in base position semantic; do
  m="$w/switchDash/$n"
  if [[ "$n" == base ]]; then m="$w/attribution"; fi
  python -m experiments.evaluation.modern_readings local/switch-extra/$n attention --models "$m" --prompts experiments/protocols/modern-transitions-extra.json --pitch-transfer
done
python -m experiments.evaluation.listening_pairs local/switch-extra/{base,position}/attention local/switch-blind-extra-position --seed 15720442930869908862
python -m experiments.evaluation.listening_pairs local/switch-extra/{base,semantic}/attention local/switch-blind-extra-semantic --seed 2244132973717487313
```

The first panel used experiments/protocols/modern-transitions.json and switchA with
seeds 14381147029957642870 and 17870404992305736597 respectively.
