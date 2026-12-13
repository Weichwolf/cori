# Joint and independent prediction of dialogue delivery

Keep Inverted. Speech and pause levels improve on dialogue, but quoted
pitch gets worse and the level adjustment fails to generalize to pauses
outside the dialogue panel. No extra fitting time is warranted for these
features.

## Training

Freeze Inverted controls and waveforms for 786 mixed speech passages
from training inventory chapters. Use 2,683 continuous turns within
sentences. The inner split holds out 560 turns by clip (first SHA256
byte below 51). The parent already knows these chapters. Keep all locked
excerpts excluded.

Fit the residuals below with equal weight on each available target.
Use the [style](neural-style.md) word clock, early and late pitch in
150 cent units, log speech duration in units of .12, and vowel spectral
balance in 3 dB units. Add mean word level relative to passage mean
in 3 dB units and interior pause level relative to speech in 8 dB units.
Measure mean square energy in gaps of at least 240 ms, omitting 70 ms
on each edge. Compare only pauses attributed to the same word on both
clocks and average their dB differences per turn. This measures room
noise and breath together. It cannot label inhalations or missing pauses.
1,929 turns support this measure, including 391 inner turns.

Use 14 structural features per turn, optionally including both neighbours
with zero padding. Shared uses a SiLU layer connected to all six outputs.
Separate partitions that layer evenly into six independent networks.
Both use 20% dropout, full batches, AdamW .008, gradient norm limit 1,
masked smooth L1 with beta .4, training targets clipped at three units
and output bounded to one. Select by mean normalized absolute error of
the four-seed ensemble (741–744) and refit on all training clips. The
inner score uses individually bounded seeds. Playback bounds the ensemble
mean. On the RTX 3060 four screening fits took 1.15–1.93 seconds with
29.5 MiB peak allocated across the experiment, excluding audio preparation.
32 screening fits and eight refits.

| Network | Hidden units | Current only, best score (step) | With neighbours, best score (step) |
|---|---:|---:|---:|
| Shared | 48 | .69920 (240) | .69742 (120) |
| Shared | 192 | .69957 (120) | .69846 (60) |
| Separate | 48 | .69891 (240) | .69512 (240) |
| Separate | 192 | .70026 (120) | .69743 (120) |

At steps 0/10/30/60/120/240 Shared 48 with neighbours reached
.77982/.71436/.70724/.69996/.69742/.70089 and Separate 48 reached
.77982/.71406/.70758/.70203/.69739/.69512. The final choices differ
by less than the seed variation.

**Training reconstruction.** Apply observed bounded corrections on the
first 64 fitting passages by SHA256 of key. Preserve the parent pitch
offset by phone phase when changing durations. Re-measure decoded PCM
across 229 turns. Early and late errors fall from 206/148 to 114/67 cents,
absolute log duration from .0729 to .0186, balance from 2.45 to 1.22 dB,
speech level from 1.24 to .52 dB and pause level from 4.77 to 1.09 dB
(165 turns). No observed corrections enter development playback.

## Text-only results

Freeze all model outputs before scoring development audio. Use 30 passages
with 108 turns and 73 measurable pause targets. Hold voiced halves fixed
across the first three readings. Level uses only Shared's speech and pause
gains in a separate rerender against Inverted. Speech and pause envelopes
are smoothed over 50 ms. Errors are means over turns.

| Reader | Early / late cents | Absolute log duration | Balance dB | Speech dB | Pause dB |
|---|---:|---:|---:|---:|---:|
| Inverted | 190 / 153 | .0681 | 2.48 | 1.107 | 4.918 |
| Shared | 184 / 157 | .0649 | 2.38 | .986 | 3.998 |
| Separate | 184 / 158 | .0643 | 2.39 | .999 | 3.985 |
| Level | 191 / 152 | .0681 | 2.48 | 1.041 | 4.102 |

The paired Inverted early/late values for Level are 191/152 on that
panel's support. Shared minus Inverted speech and pause 95% intervals
are [−.21, −.03] and [−1.35, −.47] dB (10,000 passage bootstrap draws,
seed 463). Level gives [−.14, .01] and [−1.24, −.38]. In the 61 eligible
nonfinal turns Level reduces pause error from 5.09 to 4.04 dB. In the 12
final turns it rises from 4.02 to 4.44. Excluding dialogue panel clip IDs
from the first 64 cadence development passages leaves 50 passages and
67 turns. Here Level reduces speech error from .282 to .271 dB but raises
pause error from 3.63 to 4.03 dB across 59 turns [−.11, .93].

Word pitch error in the 54 quoted turns increases from 232 to 256 and
251 cents for Shared and Separate. It falls from 202 to 164 and 168
in the 15 reporting turns. I listened to level-matched original and all
three readings at both pitch extremes. In 326-0004-9 the quieter lower
“he said” fits better but “he does not stir” lacks Cori's urgency.
In 110-0003-7 the isolated quoted word “stock” sounds like “stop” and
the voice lacks Cori's lift. A quotation can mark irony within narration.

## New dialogue

I heard 16 anonymous level-matched pairs each for Shared and Level
on the same eight prompts. Shared won three first real comparisons,
lost three and tied twice. Two of four reversals confirmed a win.
Level won twice with six ties. I reported differences on one of four
identical controls for Shared and two of four for Level. This small
single-listener panel gives little evidence of a preference. “Stop the
train” sounds too calm and “Leave the lights off” still has ordinary
voicing. CPU Separate full and streaming both read the driver's exchange
clearly, with a conspicuous pause before the reply and little urgency.
I heard no obvious clicks or loops.

Changing only “she shouted” to “she whispered” or “she said” in prompt
e gives identical delivery corrections for each architecture. The new
features see the reporting structure but omit lexical meaning. The 786
training texts contain 496 instances of “said”, eleven of “shouted”
and zero of “whispered” or “murmured”. These are token counts, not
verified speaking styles. Across all training inventory clause units
the token counts are four for “whispered”, one for “murmured”, 21 for
“quietly” and 20 for “shouted”. Test acoustic grouping of voice quality
on the broader inventory before learning to predict it from words.

## Reproduction

```bash
. local/env.sh
p=local/delivery-replay
w=local/cori-speech
mkdir -p "$p/new"
python -m experiments.neural.style_data "$p/train"
python -m experiments.neural.delivery_data "$p/train"
python -m experiments.neural.delivery_oracle "$p/train"
python -m experiments.neural.delivery_trials "$p"
python -m experiments.neural.style_data "$p/dev" --models "$w/inverted" "$p/shared" "$p/separate"
python -m experiments.neural.delivery_data "$p/dev" --evaluate inverted shared separate
python -m experiments.neural.style_score "$p/dev" inverted shared separate
python - "$p" <<'PY'
import sys, torch
from pathlib import Path
p = Path(sys.argv[1])
s = torch.load(p/"shared/attention.pt", weights_only=True, map_location="cpu")
del s["style"]
(p/"level").mkdir()
torch.save(s, p/"level/attention.pt")
PY
python -m experiments.neural.style_data "$p/leveldev" --models "$w/inverted" "$p/level"
python -m experiments.neural.delivery_data "$p/leveldev" --evaluate inverted level
python -m experiments.neural.cadence_data "$p/narration" --models "$w/inverted" "$p/level"
python -m experiments.neural.delivery_data "$p/narration" --evaluate inverted level --narration
for m in "$w/inverted" "$p/shared" "$p/separate" "$p/level"; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-delivery.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.neural.repeat_pairs "$p/repeat" --models "$p"/new/{inverted,shared}/attention --seed 3319696905931680009
python -m experiments.neural.repeat_pairs "$p/repeat" --votes=-121-12--122-112
python -m experiments.neural.repeat_pairs "$p/levelblind" --models "$p"/new/{inverted,level}/attention --seed 8036761942557903576
python -m experiments.neural.repeat_pairs "$p/levelblind" --votes=2--12------2--1-
t='“Now?” asked the driver. “Yes, now!”'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/separate" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/separate" -o "$p/stream.wav"
```
