# Pitch feedback through serialized MIDI

Continue [joint audio search](voice-search.md) from flow. The pitch
controller sees a provisional rendering of the selected samples and the
text model's register curve. Original audio enters the inventory loss
and subsequent evaluation only. The independent readings remain sealed.

## Diagnosis

On 52 inventory clips, match words by sequence to tolerate a missing
alignment label in 21-0016. Require both measured pitches. Use cents
relative to 214 Hz. The wheel column averages 60 uniformly spaced
controller readings per generated word and includes unvoiced frames.
It describes the commanded offset. Samples have their own pitch.

| Group | Words | Recording | Text target | Output | Wheel |
|---|---:|---:|---:|---:|---:|
| All | 1399 | 24.2 | 7.3 | −0.8 | 13.3 |
| Clause initial | 193 | 140.8 | 155.8 | 66.8 | 42.0 |
| Clause final | 219 | −104.6 | −192.7 | −117.6 | −72.5 |
| Target above 150 | 372 | 207.7 | 270.9 | 149.5 | 100.7 |
| Target below −150 | 330 | −148.8 | −237.2 | −151.9 | −71.9 |

A single multiplier could overshoot the low register. Estimate the
voiced pitch error with 45 ms Gaussian smoothing and separate positive
and negative target gains. Add a constant offset and an entry correction
decaying over 360 ms after each clause start. Weight both additions by
voiced occupancy. Clip the correction to ±150 cents before existing
onset guards, motion smoothing and duration compensation.

## Search

Shuffle inventory rows with seed 611. Use ten clips for search and ten
from tracks divisible by five for selection. Earlier components trained
on inventory data including those tracks. In each of five generations
retain the incumbent and draw nine candidates from a diagonal Gaussian.
Update the distribution with 75% weight on the top three candidates and
a standard deviation floor of 15% of initial width. Optimize both gains,
entry correction, offset and glide gain together.

Recompile every text through a Standard MIDI file for each distinct
setting. Render each batch with the CUDA oscillator and CPU filter.
Interpolate the baseline word probes between corresponding note attacks.
Reject a changed sample sequence. This approximate alignment saves one
forced alignment per candidate. Development measurements use fresh
alignments of actual CPU playback.

For each passage, combine these terms and give each passage equal weight.

* Mean absolute pitch error on jointly voiced probes, capped at 600 cents.
* 0.4 times the absolute pitch movement error over three of the twelve
  probe intervals within a word, capped at 300 cents before weighting.
* 300 times the fraction of reference voiced probes lost and 100 times
  the fraction of all probes spuriously voiced.
* 30 times the multiresolution Mel and level loss from joint audio search.

Of 46 settings, the last training winner moved loss from 488.193 to
485.570. On the selection set generation three won, moving loss from
456.023 to 455.212. The pitch component improved from 246.128 to
245.007 while the spectral and level term rose from 6.9965 to 7.0068.
Selected gains were 0.53 and −0.32, entry −1.79 cents, offset 15.26 cents
and glide gain 0.55. The negative low-register gain moves away from the
plan, which can already be too low on inventory words.

## Reproduction

Use the environment, flow-fit and pigment from joint audio search.
Use the variation function from [holds](holds.md) and evaluate_rhythm
from [word timing](rhythm.md). Reuse existing aligned baselines when
available. Use fresh output directories when rerunning evaluation.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
python "$s/measure_pitch_transfer.py" "$w/flow" "$w/flow-fit"
python "$s/search_melody.py" "$w/flow" "$w/flow-fit" "$w/melody-search.json" --jobs 5
params=$(python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["settings"]))' "$w/melody-search.json")
variation flow cantus "$params"
variation pigment timbre "$params"
variation flow uplift '{"register_lift":[0.6,0,60,0]}'
python "$s/clean_entry.py" "$w/flow" "$w/quietstart"
variation quietstart treble '{"register_lift":[0.53,0,0,0]}'
evaluate_rhythm 12 dev flow pigment uplift cantus timbre quietstart treble
evaluate_rhythm 32 wide flow cantus timbre
python "$s/measure_pitch_transfer.py" "$w/flow" "$w"/{flow,uplift,cantus,timbre}-dev
python "$s/vowel_motion.py" "$w"/{flow,uplift,cantus,timbre}-dev
for name in cantus quietstart; do
    python "$s/check_stream.py" "$w/$name" "$w/$name-stream" --long-first --prose
done
python tools/benchmark_synth.py "$w/cantus" "$w/cantus-dev"/*.mid
```

## Development and listening

| Cases | Voice | Mel dB | Pitch cents | Weak joins | New / extended gaps |
|---:|---|---:|---:|---:|---:|
| 12 | flow | 7.25 | 138.57 | 9/347 | 4 / 14 |
| 12 | pigment | 7.25 | 134.97 | 8/347 | 4 / 14 |
| 12 | uplift | 7.32 | 133.24 | 8/347 | 5 / 15 |
| 12 | cantus | 7.31 | 133.97 | 10/348 | 4 / 14 |
| 12 | timbre | 7.22 | 134.27 | 11/347 | 4 / 14 |
| 12 | quietstart | 7.26 | 138.57 | 9/347 | 4 / 14 |
| 12 | treble | 7.35 | 134.97 | 9/348 | 5 / 15 |
| 32 | flow | 7.33 | 148.90 | 22/846 | 7 / 35 |
| 32 | cantus | 7.33 | 148.06 | 20/847 | 8 / 36 |
| 32 | timbre | 7.31 | 148.06 | 21/846 | 8 / 34 |

Median duration error stayed at 30 ms throughout. On 34 common voiced
clause starts in the 12 clips, mean pitch rose from 130 to 151 cents
with cantus against 229 recorded. The 43 voiced endings rose from −118
to −105 against −203 recorded. On 153 common vowels median absolute
movement over 40 ms fell from 39.6 to 36.6 cents against 49.4 recorded.
The wider test gives little evidence of a general improvement. Keep flow
as baseline. In timbre's worst pitch passage 06-0099 (209 cents) the
beginnings of “languages” and “Latin” sound closer to /w/ than /l/.
Both contain the same /l/ to vowel sample 0289 despite different left
contexts. The cause still needs isolation.

A separate bank edit addresses audible noise before “No one” in 06-0034.
Inspect only silence-to-vowel and silence-to-sonorant starts. Look for
at least two 5 ms blocks of high first-difference energy before the
voiced onset. Taper the prefix over 10 ms and preserve a positive first
crossing. Three cuts changed (0027, 0067 and 0068). In quietstart I no
longer hear the brief hiss before “No”. The difference before “near”
in 06-0011 is subtler. The pronunciation of “Reuss” remains wrong.
The third sample never played on the development sets. Keep quietstart
as a local listening comparison.

Cantus and quietstart passed 21 streaming blocks with 33 and 62 ms
initial headroom after startup. Cantus occupied 29,998,455 bytes and
matched hybrid playback on 4,996,521 CPU frames. There were no delayed
attacks or early releases across the comparisons. These checks do not
establish click-free playback or hardware equivalence.
