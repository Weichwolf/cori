# Source pitch at vowel joins and final vowel timing

Start with [Bvoice24](bend-filter.md). Keep the existing one-part
catalogue addresses and patch. Use the planner's inventory text requests
to tune the recorded samples near joins where pitch bend is restricted.
The resulting bank requires fresh text compilation. Playback remains
entirely determined by the shared patch, PCM and MIDI.

## Fitting

Plan 1,416 Frankenstein inventory clips with known words. Of 35,158
candidate voiced vowel transitions, 35,036 match the edge labels and
have both stored edge pitches between 145 and 305 Hz. Use the mean
of the two planned pitches in cents relative to 214 Hz, scaled by .65
as in the [register calibration](vowel-register.md).

Give each stored edge a variable in cents. Minimize the sum of Huber
losses to the pitch request on both sides, with threshold 150 cents.
Add a quadratic prior of six observations at the current pitch and a
quadratic penalty on the difference between adjacent edges, once per
occurrence. Keep looped sustains fixed. Use six sparse weighted least
squares solves. This small sparse system runs on CPU.

The table reports mean absolute deviations from the scaled plan and
mean mismatches between neighbours, in cents. The five folds hold out
chapters by track number modulo five for this regression only. Earlier
models and sample choices used the full inventory. The packed columns
use the full fit and read back the stored pitch metadata. Both diagnostics
keep the original sample choices fixed and omit actual MIDI modulation.

| Coupling | Fold pitch | Fold mismatch | Packed pitch | Packed mismatch | Retimed samples |
|---|---:|---:|---:|---:|---:|
| Original | 121.49 | 13.56 | 121.49 | 13.56 | 0 |
| 0 | 107.27 | 55.71 | 105.73 | 56.06 | 1,364 |
| 1 | 110.72 | 31.46 | 109.75 | 31.51 | 1,341 |
| 5 | 115.94 | 13.29 | 115.70 | 14.00 | 1,218 |

Use the [edge clock](holds.md) only on fitted boundaries. Cap changes
at 235 cents, skip units with less than five cents of peak change,
taper over at most 45 ms, remap anchors and retain the original on
invalid cuts. Repack under the existing budget. A fresh extraction
and rebuild at coupling 1 reproduced every file byte for byte.

## Changing which vowel receives the hold

The new pitch and duration metadata alter the compiler's discrete
choices. In 06-0037 the Coupled bank moves a sustain in “fancy” from
/i/ to /a/. In 06-0094 “philosophy” moves from /i/ to /ɒ/. With
Coupled the planner estimates only −2 and 0 ms missing on those final
vowels. A penalty of .25 for each 25 ms of excess duration using the
existing final_vowel_weight setting leaves both choices unchanged.

Fit a median duration per final vowel label on multisyllabic clause
endings with exact word alignment in the Frankenstein inventory.
Require at least 25 examples. The 506 instances of final /i/ have
median duration 190 ms. When ranking eligible holds in these words,
award one cost unit for every 50 ms reduction of absolute error to
the median on the last vowel. Use the proposed gate length before
subsequent clock corrections. Keep the existing admission threshold.

Only two of 32 Coupled scores change with this rule. The final /i/
of “fancy” changes from 90 to 180 ms against 210 ms recorded. Word
spectral error falls from 12.25 to 5.67 dB. For “philosophy” it goes
from 80 to 170 ms against 190 recorded and from 10.17 to 6.78 dB.
I hear a less rushed ending in both. The large spectral changes partly
reflect the position of the vowel in the aligned word. Both examples
motivated the experiment. On Bvoice24 only 06-0073 changes, with the
sustain moving from /iː/ to /i/ in “secrecy”.

## Development replay and listening

Compile from text alone and replay serialized MIDI before evaluation.
The last column is mean absolute duration error in ms on the last
vowel of multisyllabic clause endings, 71 matched vowels for most
runs and 70 for Uncoupled. Use fresh alignments. Coupled uses weight
1 and Tied5 uses 5. Coupleturn adds [Turn48](wheel-residual.md).
The Last variants use the existing .25 penalty. End variants use
the learned medians.

| Run | Mel dB | F0 cents | Word pitch correlation | Weak joins | Impulse flags | Last vowel ms |
|---|---:|---:|---:|---:|---:|---:|
| Bvoice24 | 7.30 | 136.75 | .6479 | 24 | 141 | 43.52 |
| Uncoupled | 7.34 | 136.39 | .6566 | 34 | 147 | 47.43 |
| Coupled | 7.31 | 134.97 | .6509 | 25 | 156 | 44.93 |
| Tied5 | 7.34 | 136.39 | .6397 | 33 | 140 | 45.49 |
| Coupleturn | 7.34 | 140.45 | .6273 | 25 | 150 | 46.34 |
| Voicelast | 7.30 | 136.75 | .6465 | 24 | 143 | 43.38 |
| Coupledlast | 7.31 | 135.47 | .6527 | 25 | 156 | 44.37 |
| Voiceend | 7.30 | 136.75 | .6431 | 24 | 142 | 42.96 |
| Coupledend | 7.31 | 134.97 | .6511 | 24 | 156 | 43.10 |

All runs have median word duration error 30 ms and six new gaps.
Coupledend raises the 90th percentile duration error from 102 to
110 ms and has 18 impulse flags near boundaries against 19 for Bvoice24.
I still hear an abrupt “domestic circle” and a missing break after
“lectures”. In fresh prose about the outskirts of the city, the two
voices sound similar. “City” and “melody” still sound mechanical.
The new hold rule leaves that particular Coupled MIDI unchanged.
Keep Coupledend for register comparisons and Bvoice24 as baseline.
Independent chapters remain sealed.

Coupledend estimates 29,999,029 bytes including metadata and alignment
reserve. All 2,880 addresses passed CPU playback. Hybrid replay matched
all 12,597,019 CPU frames. The initial streaming run missed the first
deadline by 9.9 ms under load. Caching per-unit pitch contours at
startup gave 60 ms minimum margin across 21 blocks with identical MIDI.
Startup increased from 2.67 to 4.06 s. Load varied across runs.

## Reproduction

Use variation from [holds](holds.md) and evaluate_rhythm from
[rhythm](rhythm.md). Start with fresh directories and retain Bvoice24
and Turn48 from the earlier runs.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
for pair in 'uncoupled 0' 'coupled 1' 'tied5 5'; do
    set -- $pair
    python "$s/edge_register.py" "$w/four-books" "$w/bvoice24" "$w/$1" --coupling "$2"
done
cp -r "$w/coupled" "$w/coupleturn"
cp "$w/turn48/phrase-model.json" "$w/coupleturn/phrase-model.json"
python "$s/final_hold.py" "$w/four-books" "$w/final-hold.json"
variation bvoice24 voicelast '{"final_vowel_weight":0.25}'
variation coupled coupledlast '{"final_vowel_weight":0.25}'
variation bvoice24 voiceend "$(cat "$w/final-hold.json")"
variation coupled coupledend "$(cat "$w/final-hold.json")"
names=(uncoupled coupled tied5 coupleturn voicelast coupledlast voiceend coupledend)
evaluate_rhythm 32 wide "${names[@]}"
for name in bvoice24 "${names[@]}"; do
    python "$s/measure_vowel_timing.py" "$w/$name-wide" python
done
python tools/check_bank.py "$w/coupledend"
python tools/benchmark_synth.py "$w/coupledend" "$w/coupledend-wide"/*.mid
python "$s/check_stream.py" "$w/coupledend" "$w/coupledend-stream" --long-first --prose
```
