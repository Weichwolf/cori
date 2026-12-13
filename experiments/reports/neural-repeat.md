# Blind replication and harmonic preservation

Keep Inverted. The preference for [Text](neural-retime.md) did not repeat
on longer unseen readings. The full correction loses measurable harmonic
structure. Smoothing the correction preserves most of it but still increases
the average spectral error per passage.

## Independent listening

Use the existing seed 725 Text checkpoint (160 steps). Freeze 16 new
multi-sentence passages from text on the same neural reader. Reject corpus
overlap and normalize active levels before making pairs. Shuffle two blocks
of 16. Each prompt occurs once per block. Eight have reversed order on
repetition and eight have an identical control in one block. Four controls
use Inverted twice and four use Text twice. Balance the first side across
the real pairs. Decode only after voting. A few longer pairs had to be
played in two segments, splitting the second reading. This can affect
judgments. These are single-listener results.

| Comparison | Outcome |
|---|---|
| First real exposure per prompt | Text 2, Inverted 9, tied 5 |
| Eight reversed repeats | Same decisive choice 1, both tied 1, one tie 6 |
| Eight identical controls | First side preferred 5, tied 3 |
| All 32 presentations | First 10, second 9, tied 13 |

The first real exposure can follow an identical control. Do not count
repeats as independent preferences. The five preferences for identical
audio undermine small perceived gains in either direction, including
the earlier 27 wins across 48 pairs. The two panels differ in prompt
length, seed mix and streaming. They do not isolate a length effect.

“Keep your voice down” still has little of a whisper and “what do you
mean” lacks surprise. Both readings have a noticeable gap after “home”
in the river passage. Breaths recur at similar strength. I heard no
clear clicks or unprompted loops. I could not consistently identify a
more natural or more characteristic voice.

## Frozen acoustic comparisons

Apply each correction to the same Inverted controls, predicted pitch,
level envelopes and breath path on the GPU. No new fitting. Freeze all
five readings per development panel before scoring the recordings.
No locked excerpts are used. Half scales the Text correction by 0.5.
Envelope averages over nine adjacent mel bands with edge normalization.
Protected uses predicted voicing probability to blend the original
correction with its smoothed, mean-centred form, attenuating low bands
in the voiced component.

The first panel comprises 64 passages with 1,869 words, the second 109
with 2,905 words. Both use seed 725. Entries list first / second outcomes.
Measure harmonicity with Praat cross-correlation at five equally spaced
speech phases per word, a 10 ms step and an 85 Hz floor. Keep points
available in every reading with reference harmonics-to-noise ratio (HNR)
at least 10 dB. This leaves 4,560 of 4,896 and 6,997 of 7,569 qualifying
reference points. Median reference HNR is 18.79 / 18.95 dB. The recordings
and generated signals have different sample rates and noise floors.
Use HNR as a diagnostic, never as a perceptual score.

| Reader | Median word mel error, dB | Median HNR, dB | Median absolute HNR error, dB | Stop burst MAE, dB |
|---|---:|---:|---:|---:|
| Inverted |5.428 / 5.428|17.25 / 17.10|3.738 / 3.783|6.170 / 5.714|
| Text |5.466 / 5.468|15.59 / 15.43|4.339 / 4.454|6.075 / 5.609|
| Half |5.444 / 5.447|16.46 / 16.30|3.965 / 4.078|6.116 / 5.650|
| Envelope |5.436 / 5.429|17.39 / 17.21|3.728 / 3.778|6.224 / 5.759|
| Protected |5.443 / 5.433|17.28 / 17.08|3.741 / 3.819|6.129 / 5.701|

On the second panel, Text reduces voiced support from 20,816 to 20,383.
Envelope retains 20,814. Text increases mean passage word error by 0.041
dB [0.036, 0.047] and Envelope by 0.018 [0.015, 0.021] using 10,000 paired
passage bootstrap draws with seed 720. Envelope reduces motion error from
0.1522 to 0.1427 but increases stop burst MAE on both panels. The 498 and
738 stop measurements use the previous study's final 60 ms proxy. The
previously promising stop improvement therefore comes with a voicing cost.

I listened to matched originals, parent and candidates, including best
and worst word errors for Text on both panels. “Nor did I know” loses
the airy ending. The lift into “clearer again” and pause before “nearer”
remain weak. Text sounds slightly dry in “anxious thoughts”. “Double
existence” still pauses too long. With Envelope, “Good God, Margaret”
breaks after the name where Cori carries straight on. Protected loses the
hesitation after “yet”. Half leaves the inhale after “pit” much weaker
than in the recording. The reader remains recognisable, with too little
change of tone between narration and quoted speech.

## Separate pronunciation check

I heard “hears” as “his” in the new dog passage. The UK dictionary drops
the second vowel of “hear” before /z/. Restore it only for the exact
default entry in clause mode, preserving explicit choices. On twelve
new blind pairs I preferred the correction on all four “hears” prompts.
A simultaneous trial using /j ʉː s/ before “to” for clause-initial personal
subjects lost all four habitual examples and was discarded. Four unrelated
controls were identical. A fresh GPU render verified the final code
retains the corrected PCM on the four “hears” examples and the old PCM on
the other eight. CPU full and streamed readings both made “hears” clear,
with a longer pause in the stream. CPU and GPU PCM differ. The acoustic
and longer listening panels preceded this lexical change.

## Reproduction

Use the lab environment. For exact historical readings use the front end
from 0fb5a24 with the new analysis tools and acoustic shaping support,
before applying the “hears” change. The final lexical test only needs
the original and current front ends. The discarded “used to” variant
is not deployed.

```bash
. local/env.sh
p=local/repeat-replay
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.repeat_models local/retime/fit/725/text "$p/fit"
for i in full confirm; do
  split=()
  if test "$i" = confirm; then split=(--remainder); fi
  python -m experiments.neural.cadence_data "$p/$i" --models "$w/inverted" "${split[@]}"
  python -m experiments.neural.acoustic_playback "$p/$i" "$p/fit" --seed 725 --modes text half envelope protected "${split[@]}"
  python -m experiments.evaluation.rhythm_metrics "$p/$i" inverted fit-{text,half,envelope,protected} "${split[@]}"
  for tool in experiments.neural.retime_stops experiments.neural.acoustic_score experiments.evaluation.repeat_harmonics; do
    python -m "$tool" "$p/$i" "${split[@]}"
  done
done
for m in "$w/inverted" local/retime/fit/725/text; do
  python -m experiments.evaluation.modern_readings "$p/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-repeat.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.neural.repeat_pairs "$p/blind" --models "$p"/{inverted,text}/attention --seed 8311007285583706648
python -m experiments.neural.repeat_pairs "$p/blind" --votes=1--121-12-2-1-21-12--21-12-12--2
# Run once with each front end, setting version to before and verified.
python -m experiments.evaluation.modern_readings "$p/$version" neural --prompts experiments/protocols/modern-hears.json --corpus "$w/dash-joins/four-books/clips.json"
python -m experiments.evaluation.listening_pairs "$p"/{before,verified}/neural "$p/words" --seed 2485681013573230759
t='He hears the gate. She hears it too.'
CUDA_VISIBLE_DEVICES='' ./cori.py neural "$t" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fit/725/protected" -o "$p/cpu-stream.wav"
```
