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
