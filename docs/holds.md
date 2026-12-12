# Pitch motion and sustained vowels

Continue [joint optimization](joint.md) from syntax. All fitting uses
inventory chapters. The 21 streaming blocks include one development
sentence and twenty modern sentences. Those sentences have no paired
target recordings. Use the same 12 development texts and alignment
protocol as in the joint experiments. Keep the independent chapters sealed.

## Reproduction

Use the local four-book environment from the handoff. Run from the
repository root with fresh output directories.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
variation() {
    cp -r "$w/$1" "$w/$2"
    python - "$w/$2/phrase-model.json" "$3" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
model = json.loads(path.read_bytes())
model.update(json.loads(sys.argv[2]))
path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
PY
}
variation syntax near '{"sustain_pitch_weight":1.2}'
python "$s/hold_context.py" "$w/four-books" "$w/near" "$w/near-context.json" --jobs 5
python "$s/hold_bank.py" "$w/four-books" "$w/near" "$w/near-context.json" "$w/cover"
python "$s/edge_clock.py" "$w/cover" "$w/edgeclock" --depth .75
python "$s/edge_clock.py" "$w/cover" "$w/unity" --full --depth 1
python "$s/hold_context.py" "$w/four-books" "$w/cover" "$w/cover-context.json" --jobs 5
python "$s/edge_clock.py" "$w/cover" "$w/intent" --full --depth 1 --context "$w/cover-context.json"
variation unity lilt '{"register_gain":1.12,"register_target":1.2,"register_weight":0.5,"pitch_feedback":1.0,"pitch_strength":0.98,"glide_gain":0.8}'
```

* Near adds a soft pitch cost to eligible holds. The biased catalogue
  guard restricts pitch bend to 45 cents either way around Note On.
  On “half” the old selector chose a 253–259 Hz vowel for a target
  of 212 Hz. Playback reached 256 Hz before dropping to 206 Hz.
  The 211–208 Hz replacement stays near the requested pitch.
* Cover uses 9,349 held notes planned from 1,416 inventory texts. For
  each phone sample up to 400 aligned long vowels with seed 450,
  retaining up to 100 stable candidates with legal loop returns.
  Optimize the best available match per request by exchanging one
  stored take at a time. Costs include both spectra, local pitch,
  wheel range at attacks, level and predicted repeat time. A slot may
  use the greater of its original storage and 20 pages. In six or fewer
  passes 101 of 114 slots acquired new source recordings. Mean minimum
  training cost fell from 11.66 to 10.16. This proxy ignores key conflicts
  and the compiler's final admission threshold. Recompile to evaluate.
* Edgeclock changes the sample clock for up to 45 ms on either side of a
  voiced boundary, moving pitch partway toward 214 Hz. Retime internal
  anchors and repack the actual samples. Source interval annotations
  still describe the recording. This operation shifts formants too.
  Unity uses stronger correction including the looped vowels. Re-select
  and blend legal loop points after interpolation. Keep the original
  on failed crossing or loop checks. Intent uses per-edge targets from
  10,032 fresh inventory requests, shrinking median predictions toward
  214 Hz with ten pseudo-observations. Lilt changes wheel feedback only.

## Checks and interpretation

After generating development cases as in the joint experiments, run
the following for each bank. Use joint_report.py with all cases to
check text and recording identity before comparing.

```sh
name=unity
python tools/check_bank.py "$w/$name"
python "$s/check_stream.py" "$w/$name" "$w/$name-stream" --long-first --prose
python "$s/hold_motion.py" "$w/$name" "$w/$name-stream"
python "$s/hold_motion.py" "$w/$name" "$w/$name-dev"
python tools/benchmark_synth.py "$w/$name" "$w/$name-dev"/*.mid
```

Count the largest absolute step in consecutive voiced 10 ms observations
from just before a held note to 10 ms after Note Off. Also report large
differences across one missing pitch frame separately. These counts can
include pitch tracking errors. An octave-sized reading should trigger
listening review. Notes can change across variants.

| Bank | Mel dB | F0 cents | Duration ms | Weak joins | Flags | Dev steps >150 cents | Stream steps >150 cents |
|---|---:|---:|---:|---:|---:|---:|---:|
| syntax | 7.33 | 136.75 | 40 | 34/346 | 59 | 7/91 | 7/64 |
| near | 7.24 | 134.97 | 40 | 29/346 | 58 | 5/91 | 7/64 |
| cover | 7.17 | 136.75 | 30 | 28/350 | 57 | 6/96 | 3/67 |
| edgeclock | 7.21 | 138.57 | 30 | 14/353 | 58 | 2/96 | 1/67 |
| unity | 7.33 | 140.18 | 30 | 6/351 | 51 | 0/96 | 1/67 |
| intent | 7.24 | 138.57 | 30 | 14/348 | 52 | 2/96 | 0/67 |
| lilt | 7.38 | 134.97 | 30 | 8/351 | 59 | 2/96 | 1/67 |

Unity still has one development jump across a missing frame. Intent has
two such jumps on the stream. On “headphones” edgeclock's gap in
voicing hides a change from about 246 to 194 Hz. Unity keeps the same
region voiced and audibly steadier. “Half” still has a hard onset. At
the end of 06-0079 “instructors” sounded more connected with unity,
though the phrase was rushed. In 06-0034 the vowel of “grace” sounded
flat and “caprice” indistinct. No general audiobook-quality result.

Cover and unity rebuilt byte-identically and occupied 29,908,895 and
29,852,916 bytes. Hybrid GPU oscillator and CPU filter playback matched
CPU across 4,929,808 and 4,931,676 frames respectively. Both streams
met all 21 deadlines after warmup. Unity delivered its first block in
397 ms with 53 ms remaining. These measurements cover the Python
reference only.

## Directed vowel movements

Train the existing vowel contour model on 156,196 voiced inventory
vowels. Gesture adds 305 three-point profiles to unity. Glide also
fits the signed change from 23% to 77% of a vowel. Use the same stress
table for the phrase and direction models. Of 86,714 aligned training
vowels, 17,794 were in chapters divisible by five. Their signed step
prediction correlation was 0.434 with median absolute error 45.9 cents
before the final refit. Other planner components already saw those
chapters. Use this split only as a diagnostic.

```sh
python "$s/vowel_pitch.py" "$w/four-books" "$w/vowel-shapes.json" --jobs 5
variation unity gesture "$(cat "$w/vowel-shapes.json")"
python "$s/vowel_direction.py" "$w/four-books" "$w/unity" "$w/clock-direction.npz" \
    --jobs 4 --fit "$w/clock-direction.json"
variation gesture glide "{\"vowel_direction\":$(cat "$w/clock-direction.json"),\"direction_feedback\":1.15,\"long_slope\":1.0,\"slope_onset_ms\":60,\"glide_gain\":1.0}"
# Generate and align the same development cases for each variant first.
python "$s/vowel_motion.py" "$w/syntax-dev" "$w/cover-dev" "$w/unity-dev" \
    "$w/gesture-dev" "$w/glide-dev"
```

Require the same word index, word, vowel sequence and ordinal, at least
65 ms duration and five voiced observations. Of 516 common labels only
134 qualified across the five runs and the original. Measure the net
absolute pitch change over the central 40 ms. Subtract net change from
total absolute movement to quantify reversals. A continuous rise or
fall has zero reversal. Restrict conclusions to this matched subset.

| Signal | Median net cents | Median largest 10 ms step | p90 reversal cents | p90 net cents |
|---|---:|---:|---:|---:|
| Original | 51.99 | 22.41 | 14.33 | 183.40 |
| Syntax | 16.42 | 14.85 | 64.71 | 82.24 |
| Cover | 16.93 | 14.75 | 67.60 | 81.19 |
| Unity | 17.95 | 12.98 | 53.70 | 83.92 |
| Gesture | 35.27 | 17.38 | 47.08 | 96.30 |
| Glide | 41.43 | 21.88 | 45.94 | 94.40 |

The typical slope improved while large natural falls remain scarce.
Gesture reached 7.28 dB, 134.27 cents and 30 ms with 6/352 weak joins
and 49 flags. Glide reached 7.25 dB, 134.27 cents and 30 ms with 7/352
weak joins and 56 flags. Both still have four new and fourteen extended
gaps. The 90th percentile word duration error is 120 ms. “Grace” now
has audible movement, though “liberty” and “caprice” remain rushed.
“Thursday” on the modern stream still has an unclear consonant.
Keep cover for the spectral baseline and gesture and glide as alternative
pitch comparisons. None qualifies as the final voice.

The first gesture stream missed its initial deadline by 43 ms while
training was running. Precompute the 114 reusable vowel flank spectra
before accepting text and load the stress dictionary once. In a separate
run without concurrent training, first delivery took 373 ms for gesture
and 387 ms for glide after about 2.53 seconds startup. Both completed 21
blocks without a late delivery. Their MIDI and audio matched the earlier
streams byte for byte. Contention and caching both changed, so the timing
difference cannot be attributed solely to the cache.

The final paired report verified all nine variants on the same text and
reference audio. No clipping, early releases or congested MIDI events
were detected. All have one same-sample retrigger within 600 ms. Gesture
and glide occupied 29,859,319 and 29,860,533 bytes. CPU playback matched
the hybrid renderer on 4,930,601 and 4,930,347 frames. In glide the
largest development step in a held vowel occurs near 1.008 seconds in
06-0059. Listening there revealed the compressed end of “philosophy”
running into “is”. “Philosophy” and “genius” were 160 and 170 ms short.
The timing of longer words still needs work.
