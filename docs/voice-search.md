# Joint search on rendered speech

Use [flow](rhythm.md) as the starting point. The search changes the actual
sample PCM, two parallel BP12 coefficients (cutoff and resonance controls)
and two controller maps on a fixed note sequence. This is a derivative-free
cross-entropy method. It does not train a reinforcement learning policy.

## Procedure

1. Compile two eligible inventory texts per Frankenstein training chapter.
   Shuffle the resulting 52 passages with NumPy seed 611. Use 12 passages
   for search, reserve all ten from chapter numbers divisible by five for
   model selection and score the remaining 30 only after export. Earlier
   bank training used inventory audio from these chapters.
2. Decompose each editable sample into four complementary bands using
   differences of Gaussian smoothers at scales set by 450, 1600 and 4300 Hz.
   Protect the ends, low peaks, inhalations and loops. Derive a conservative
   per-sample headroom bound for gains up to 3 dB either way. Keep PCM
   length, zone and sampling rate unchanged.
3. Start at flow. In each of six generations retain the incumbent, sample
   eleven candidates from a diagonal Gaussian and score the resulting
   twelve settings. Round band gains to hundredths of a dB, all other
   controls to integers. Mix 70% of the best four candidates' mean and
   standard deviation with 30% of the previous values. Floor the standard
   deviation at 12% of its initial value.
4. Each evaluation renders a batch of passages. Use CUDA for PCM changes,
   oscillator playback and spectral analysis, CPU for the filter and
   amplifier. Hold note timing, bend, word windows and CC event times
   fixed. Quantize both CC curves to seven bits. Average the absolute
   differences of frame-centred log-Mel spectra at 12 points per matched
   word. Weight 440, 1102 and 1764 sample windows by 0.22, 0.50 and 0.28.
   Add 0.20 times the mean absolute error in relative frame level. Give
   each passage equal weight. This objective does not measure articulation,
   pitch motion, impulses or speech rhythm directly.
5. Compare each generation winner and the baseline on the ten selection
   passages. Export the best, recompile the texts, write fresh SMFs, play
   on CPU and realign. Recompiling can change gain feedback, sample
   alignment and note scheduling. The GPU trial scores are approximations.

## Reproduction

Use Bash with the four-book environment and fresh output folders under
local/. Reuse the evaluate_rhythm function from [word timing](rhythm.md).

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
calibrate_search() {
    b="$w/$1"
    o="$b-fit"
    python "$s/calibrate_voice.py" "$w/four-books" "$b" "$o" --count 2
    python "$s/realign_book.py" "$b/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$o/clean" "$o"
}
calibrate_search flow
search=(python "$s/voice_search.py" "$w/flow" "$w/colour.json")
"${search[@]}" --fit "$w/flow-fit" --seed 611 --iterations 6 --size 12
"${search[@]}" --export "$w/pigment"
"${search[@]}" --export "$w/contrast" --parts midi
"${search[@]}" --export "$w/tint" --parts pcm
"${search[@]}" --export "$w/bandpass" --parts patch
calibrate_search pigment
for name in flow pigment; do
    python "$s/voice_search.py" "$w/$name" "$w/colour.json" --replay "$w/$name-fit"
done
evaluate_rhythm 12 dev flow contrast tint bandpass pigment
evaluate_rhythm 32 wide flow pigment
python "$s/check_stream.py" "$w/pigment" "$w/pigment-stream" --long-first --prose
python tools/benchmark_synth.py "$w/pigment" "$w/pigment-dev"/*.mid
```

## Results

Generation five won on the selection tracks (6.99416 to 6.97086).
Band gains were −0.53, +0.14, −0.82 and −0.11 dB from low to high.
BP12 moved from 104/12 to 96/19. Scale CC53 by 7/8 and CC2 excursions
around 80 by 1.47. Preserve zero and clip to the available range.

| Recompiled CPU objective | Flow | Pigment |
|---|---:|---:|
| 12 search clips | 7.15103 | 7.11524 |
| 10 selection clips | 6.99416 | 6.95541 |
| 30 other inventory clips | 7.00155 | 6.98278 |

The following development measures use the usual separate scoring protocol.
Level is the median word-body error. Flags count isolated impulse candidates.

| 12 passages | Mel dB | Pitch cents | Duration ms | Level dB | Flags |
|---|---:|---:|---:|---:|---:|
| Flow | 7.25 | 138.57 | 30 | 2.40 | 54 |
| Patch | 7.23 | 137.66 | 30 | 2.43 | 54 |
| MIDI | 7.27 | 137.66 | 30 | 2.23 | 53 |
| PCM | 7.30 | 134.97 | 30 | 2.39 | 52 |
| Joint | 7.25 | 134.97 | 30 | 2.25 | 53 |

Small pitch score differences can result from different alignments and
voicing decisions. No pitch controller was trained here. The joint run has
six boundary flags, including a new one at 8.695 s in 06-0059. Listening
around “led to my predilection” I hear abrupt syllable transitions but
cannot isolate a new click with confidence. In 06-0028 the stronger
emphasis does little to separate “prefer educating your niece”. The
breath and change of register after “proposition” are still unconvincing.

Pigment occupies 29,998,431 bytes under the current accounting. The
21-block streaming run had 63 ms initial headroom after startup. Hybrid
playback matched all 4,995,235 CPU frames, taking 196 ms plus 16 ms setup
for the batch on the RTX 3060. The single-part hardware path remains
unverified. Independent readings remain sealed.

A second search with the same seed reproduced the complete JSON profile
byte for byte. On 32 development clips, flow to pigment, median Mel moved
from 7.33 to 7.30 dB and pitch from 148.90 to 148.79 cents. Word duration
remained 30 ms with a 110 ms 90th percentile. Word-body level error moved
from 2.23 to 2.19 dB. Weak joins fell from 22 to 21 of 846 but boundary
flags rose from 17 to 20. No delayed attacks or early releases occurred.

The extra new gap (eight versus seven) is “he” in 06-0102 crossing the
35 ms threshold from 30 to 40 ms. The more conspicuous discrepancy by
ear is the preceding break after “gentle”. Both versions separate the
clauses too strongly. Pigment measures 400 ms against 50 ms recorded.
The planner requests 388 ms. In reading_pause.observations with all
books enabled, 122 non-paragraph commas before “but” after at most
four words have median gap 420 ms. Only ten fall below 120 ms.
Shortening all these pauses to fit a single reading is poorly motivated.
Retain the joint search as a reproducible experiment. Keep flow as the
timing baseline until a clearer listening advantage emerges.
