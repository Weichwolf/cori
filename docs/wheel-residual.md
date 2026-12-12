# Learning the available pitch correction

Start with [rounded](labial.md). In 52 inventory passages the first
word of a clause has mean pitch +148 cents relative to 214 Hz in the
recording, +171 in the text plan and +92 after MIDI playback. The last
word averages −115, −197 and −91 respectively. This comparison requires
voiced observations. It misses clauses whose first word has no pitch.

## Training

1. Recompile each inventory reading and require a byte match to its
   calibration SMF. Capture the provisional pitch and wheel positions
   after smoothing and before unvoiced word timing correction. At each
   4 ms knot, compute the remaining travel in both directions under the
   existing sample-selection bounds.
2. Estimate projected pitch by adding the blurred wheel change to
   provisional pitch. Use 14 inputs including text register, residual,
   local gesture, distance to clause boundaries, comma entry and prior
   bend. Taper the features with voiced occupancy and distance from
   guarded attacks. At playback the compiler needs only its own preview.
3. Map 12 aligned probes per word from the calibration render to the
   source clock by interpolation between corresponding note attacks.
   Take the nine nearest correction knots, apply a linear predictor,
   a 150-cent scaled tanh and the available travel limits. Approximate
   the pitch estimator response with Gaussian weights of width 1.25
   knots. This approximation ignores subsequent timing adjustments,
   changes in voicing and serial scheduling. Check exported MIDI afresh.
4. Fit on 8,190 jointly voiced probes within 850 cents of 214 Hz.
   Select on 1,715 from chapters divisible by five. Earlier components
   saw these inventory chapters. Minimize mean sqrt(error² + 60²) in
   cents plus 0.35 times mean sqrt(motion error² + 40²) for pairs three
   probes apart in one word. Add the squared difference in pitch standard
   deviation times spread / 200 and 0.00045 times squared coefficient
   norm. Run CUDA Adam in double precision from zero for 200 updates at
   learning rate 1.5. Select every five steps after rounding to tenths,
   omitting coefficient cost. A second fit reproduced the complete JSON.
5. Compare spread 0, 0.25 and 0.8. Selection chose updates 45, 20 and
   200 respectively. On 1,392 common voiced inventory words after CPU
   playback and realignment, the mean absolute error was 152.3 cents
   for rounded, 150.5 for 0.25 and 152.9 for 0.8. Initial words moved
   from +90 to +118 and +135 against +147 recorded. The higher spread
   overshot at clause ends, moving from −91 to −128 against −115.

## Development

Use chapter 6 text only for inference. Reopen recordings for measurement.
Soft and smooth minimize squared deviations from the learned correction
plus eight times squared first differences using 24 accelerated projected
gradient steps. Mild and brake additionally reduce the part of downward
bends beyond one semitone by 60% and upward excess by 26% before smoothing.
All eight runs use identical sample banks and synth settings.

| Run | Spread | Mel dB | Pitch cents | Word pitch SD | Correlation | Weak joins | New / extended gaps | Boundary flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rounded | — | 7.29 | 138.57 | 144.94 | .6270 | 20 | 6 / 34 | 21 |
| Wheelmae | 0 | 7.30 | 140.45 | 141.97 | .6382 | 22 | 7 / 34 | 22 |
| Wheelmid | .25 | 7.37 | 137.79 | 161.71 | .6494 | 24 | 6 / 34 | 23 |
| Wheelspan | .8 | 7.44 | 136.75 | 179.61 | .6491 | 24 | 8 / 32 | 22 |
| Wheelsoft | .25 | 7.33 | 136.75 | 158.34 | .6470 | 24 | 6 / 33 | 19 |
| Wheelsmooth | .8 | 7.36 | 138.57 | 172.52 | .6503 | 21 | 7 / 34 | 24 |
| Wheelmild | .25 | 7.29 | 145.22 | 144.20 | .6162 | 19 | 7 / 36 | 24 |
| Wheelbrake | .8 | 7.29 | 141.82 | 154.68 | .6157 | 19 | 7 / 35 | 23 |

Median word duration error stays at 30 ms. Word pitch SD is measured
after centring each passage. The original is near 243 cents. Wheelsoft
improves mean error on 93 voiced clause starts from 190.5 to 169.3 cents,
but on 109 endings it increases from 123.3 to 125.2. On 776 common vowel
centres the mean absolute pitch error falls from 169.8 to 168.7 cents.
A 95% passage bootstrap interval for the change spans −2.8 to +0.5 cents.
Voiced coverage falls from 82.58% to 82.06%.

For 385 common steady vowel windows the median absolute displacement
over 40 ms increases from 41.9 to 43.4 cents against 46.7 recorded.
The 90th percentile excess motion over net displacement increases from
58.0 to 73.1 cents against 17.7 recorded. Abrupt reversals remain a
problem. Keep wheelsoft for pitch comparisons and rounded as baseline.

For a separate diagnostic, replay at neutral speed and remap attacks,
releases, breath, balance and filter automation to integrated source
time. This counterfactual changes pitch and duration. In wheelsoft's
121 vowel centres bent down by at least a semitone, median spectral
distance rises from 5.72 dB at neutral speed to 7.05 performed. For
118 centres within 50 cents, both distances are 6.14 dB. These are
within-group medians from the vowel diagnostic, separate from word Mel.
They suggest investigating independent control of pitch and timbre.

In 06-0053 the opening sounds more animated, but “circle I include”
still runs together. Pitch error falls by 22 cents. In 06-0028 it
rises by 17 cents and “prefer educating” remains compressed. The
prominence of “yet” and “more grace” changes in 06-0034. In 06-0064
“book” remains short and “and said” sounds close to “am said”. The
source of the final sample really is “said” in inventory clip 320-0024,
despite the dictionary label matching “side”. The new “quiet streets”
prompt retains a rushed ending.

Wheelsoft occupies 29,999,035 bytes. All 2,880 addresses passed bank
replay. Hybrid playback matched all 12,590,948 CPU frames. Streaming
reproduced the MIDI with 58 ms minimum headroom after startup. All 32
MIDI files and CPU renders matched on a second compilation. Concurrent
G2P calls originally removed each other's extracted symbol tables.
With MFA_ROOT_DIR set, each call now uses a private extraction directory
sharing pretrained archives. Concurrent pronunciation checks passed.

## Reproduction

Use calibrate_search from [audio search](voice-search.md), variation from
[holds](holds.md) and evaluate_rhythm from [rhythm](rhythm.md). Use fresh
directories. Keep the independent chapters sealed.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
calibrate_search rounded
python "$s/fit_wheel_residual.py" "$w/rounded" "$w/rounded-fit" "$w/wheel-fit3.json"
names=(wheelmae wheelspan wheelmid wheelsmooth wheelsoft wheelbrake wheelmild)
for name in "${names[@]}"; do
    params=$(python - "$w/wheel-fit3.json" "$name" <<'PY'
import json,sys
name = sys.argv[2]
index = 0 if name=="wheelmae" else 1 if name in ("wheelspan","wheelsmooth","wheelbrake") else 2
model = json.load(open(sys.argv[1]))[index]
if name in ("wheelsmooth","wheelsoft","wheelbrake","wheelmild"):
    model["smooth"] = 8
if name in ("wheelbrake","wheelmild"):
    model["temper"] = [1.5,.35]
print(json.dumps({"wheel_residual":model}))
PY
)
    variation rounded "$name" "$params"
    python - "$w/$name/bank.json" <<'PY'
import json,sys,pathlib
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps(json.loads(path.read_bytes()),ensure_ascii=False,separators=(",",":")))
PY
done
calibrate_search wheelmid
calibrate_search wheelspan
python "$s/measure_pitch_transfer.py" "$w/rounded" "$w"/{rounded,wheelmid,wheelspan}-fit
evaluate_rhythm 32 wide "${names[@]}"
pair=("$w"/{rounded,wheelsoft}-wide)
python "$s/measure_pitch_transfer.py" "$w/rounded" "${pair[@]}"
python "$s/measure_vowel_register.py" "$w/rounded" "${pair[@]}"
python "$s/vowel_motion.py" "${pair[@]}"
python "$s/measure_bend_spectrum.py" "$w/wheelsoft" "$w/wheelsoft-wide" python
python tools/check_bank.py "$w/wheelsoft"
python tools/benchmark_synth.py "$w/wheelsoft" "$w/wheelsoft-wide"/*.mid
python "$s/check_stream.py" "$w/wheelsoft" "$w/wheelsoft-stream" --long-first --prose
```

## Reversals near sample attacks

Continue with [Bvoice24](bend-filter.md). Compare 40 ms windows with
five pitch estimates 10 ms apart. Excess motion is total absolute pitch
travel minus absolute displacement, measured in cents. A rise of 50 cents
followed by a return to the original pitch gives 100 cents of excess.
Large values can come from tracking errors. The metric cannot establish
whether a listener hears a defect.

In 06-0036, “in” near 6.325 s, the measured pitch relative to 214 Hz
goes from −253 to −108 and back to −253 cents. The note starts at
6.326 s. The wheel goes from about −212 to −45 cents at the attack
and back to −235. Onset guards preserve sample selection, limiting
the wheel to ±45 cents around Note On. Several other large excursions
occur close to the same constraint. The selector must still work on
all notes after retiming, phase adjustment and DIN scheduling.

### Projected correction

After the learned wheel correction, estimate the change in preview
pitch by averaging adjacent wheel changes and smoothing with a Gaussian
of 1.25 knots. Estimate a local direction from up to 80 ms of projected
pitch. Skip unvoiced intervals and preview jumps of 180 cents or more
per knot. Penalize motion over three knots (12 ms) opposing that
direction by more than five cents. For a predicted displacement below
five cents in magnitude penalize excess in either direction.

Minimize the squared wheel update plus its squared first differences
and the weighted squared distance of predicted motion from that interval.
Use 30 accelerated gradient steps with projection onto the existing
catalogue and wheel constraints. An optional anchor penalizes the
squared update after smoothing over four knots. The Lipschitz bound
is 5 + 4 times the motion weight + the anchor weight. Round to MIDI
wheel units before the unvoiced word clock. No target audio enters
this calculation.

* Steady4 and Steady24 use the indicated motion weights.
* Bounded18 uses weight 24 and also penalizes forward steps above
  18 cents plus 1.5 times the local glide magnitude.
* Anchor12 uses weight 24 and anchor weight 12.
* Turn12 and Turn48 limit the motion penalty to steps whose central
  knots come within four knots of a guarded attack and within four
  steps of a predicted violation over 20 cents. Regularization still
  couples adjacent wheel updates.

### Development and listening

The vowel column gives the 90th percentile of excess motion at 377
common voiced vowel centres across all runs and the original, with
fresh alignments. Original p90 is 17.17 cents. The attack columns
use 1,050 common voiced Note Ons from 2,607 triggers, including non-vowel
contexts, measured on CPU playback of the actual MIDI. Match the
sequence of sample files before comparing. These windows can overlap.
All runs have median duration error 30 ms.

| Run | Vowel p90 | Attack p90 | Attacks >100 | Mel dB | F0 cents | Word pitch correlation | Weak joins | New gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bvoice24 | 65.78 | 205.14 | 321 | 7.30 | 136.75 | .6479 | 24 | 6 |
| Steady4 | 46.88 | 146.79 | 217 | 7.30 | 138.57 | .6428 | 21 | 6 |
| Steady24 | 33.30 | 109.49 | 118 | 7.32 | 140.45 | .6296 | 24 | 6 |
| Bounded18 | 40.66 | 111.45 | 123 | 7.32 | 143.16 | .6104 | 23 | 7 |
| Anchor12 | 48.83 | 144.49 | 188 | 7.31 | 138.57 | .6389 | 21 | 6 |
| Turn12 | 47.10 | 117.08 | 133 | 7.33 | 138.57 | .6302 | 21 | 6 |
| Turn48 | 39.79 | 99.27 | 103 | 7.32 | 139.37 | .6255 | 20 | 6 |

For the 103 vowel centres within 20 ms of a baseline attack, Turn48
reduces mean excess from 49.97 to 28.90 cents. The paired change has
a descriptive 95% interval of −30.04 to −12.04 over 5,000 passage
resamples. At the remaining 274 centres it changes by −0.06 cents
(−2.21 to +2.04). Cori averages 5.08 in both groups. Median net
motion is 42.19 cents for Bvoice24, 41.27 for Turn48 and 46.93
recorded. Turn48 has 144 impulse flags including 21 near boundaries
against 141 and 19 for Bvoice24.

I hear a slightly steadier “capable” on Steady24. In 06-0036 the
transition into “airy” still sounds like an extra consonant. “And,
though” is rushed and has a sharp pitch discontinuity near 1.94 s
even on Turn48. In 06-0099 “Latin” still has a hard onset. Steady24
reports an octave-sized jump in “constantly” in 06-0053. The nearby
pitch readings suggest a possible tracking error. On the prose stream
“Thursday morning” and “red balloon” remain synthetic and the audible
difference between Bvoice24 and Turn48 is small. Keep Turn48 for
comparisons. The pitch error and reduced word melody correlation
argue against replacing Bvoice24. Independent chapters remain sealed.

On 290 common voiced attacks of 705 in the 21-block prose stream,
Bvoice24, Turn12, Turn48 and Steady24 have 93, 37, 25 and 34 reversals
above 100 cents. Before caching per-unit contours, the first block
missed the deadline by 18.7 ms on Turn12 and 3.2 ms on Steady24 under
load. After caching, minimum margins were 28.5, 24.3 and 63.4 ms for
Turn12, Turn48 and Steady24. Turn48 startup rose from 2.59 to 4.08 s.
Load varied across tests. MIDI matched byte for byte before and after
caching for all three variants. Turn48 hybrid replay matched all
12,592,759 CPU frames. Its 2,880-zone estimate is 29,999,430 bytes.

### Reproduction

Use the variation and evaluate_rhythm functions linked above and a
fresh output path for each run.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
names=(steady4 steady24 anchor12 bounded18 turn12 turn48)
for name in "${names[@]}"; do
    params=$(python - "$w/bvoice24/phrase-model.json" "$name" <<'PY'
import json,sys
name = sys.argv[2]
model = json.load(open(sys.argv[1]))["wheel_residual"]
model["steady"] = {"steady4":4,"turn12":12,"turn48":48}.get(name,24)
if name.startswith("turn"):
    model["attack_only"] = True
if name=="anchor12":
    model["anchor"] = 12
if name=="bounded18":
    model["glide_limit"] = 18
print(json.dumps(dict(wheel_residual=model)))
PY
)
    variation bvoice24 "$name" "$params"
done
evaluate_rhythm 32 wide "${names[@]}"
runs=("$w/bvoice24-wide")
for name in "${names[@]}"; do runs+=("$w/$name-wide"); done
python "$s/vowel_motion.py" --attacks "${runs[@]}"
python "$s/attack_motion.py" "$w/bvoice24" "${runs[@]}"
for name in turn12 turn48 steady24; do
    python tools/check_bank.py "$w/$name"
    python tools/benchmark_synth.py "$w/$name" "$w/$name-wide"/*.mid
    python "$s/check_stream.py" "$w/$name" "$w/$name-stream" --long-first --prose
done
python "$s/attack_motion.py" "$w/bvoice24" "$w"/{bvoice24,turn12,turn48,steady24}-stream
```
