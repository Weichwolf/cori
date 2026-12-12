# Vowel filtering during pitch bends

Start with [wheelsoft](wheel-residual.md). The neutral-speed comparison
suggests that changing sample speed shifts vowel resonances along with
the fundamental. Test how much of this can be corrected with a single
parallel BP12. The compiler analyzes its own MIDI preview. The player
receives only standard MIDI, shared PCM and the patch.

## Inventory calibration

Use 52 inventory readings. Recover 967 matching vowel centres with at
least 60 ms duration in both alignments. Compare the 28-band level-centred
spectra after serial MIDI replay and after remapping to neutral speed.
Among centres bent by at least a semitone, mean added spectral distance
was 1.28 dB for /aw/ (17), 1.28 for /i/ (31), 1.25 for /ɑː/ (13) and
0.59 for /iː/ (51). Changing playback speed also changes pitch and
duration. This comparison does not isolate formants perfectly.

For a frequency ratio r, estimate the unshifted envelope at frequency f
from the current envelope at f times r. Approximate this by the local
slope against log frequency multiplied by log r. Smooth over 1.25 mel
bands first. Fit a common multiplier on this correction and an intercept
and bend coefficient per band. Use five ridge solves with a 4 dB Huber
threshold. The targets are smoothed spectral residuals to Cori. Hold out
183 centres from tracks divisible by five. Mean spectral distance on these
centres is 7.034 dB before correction, 6.830 for the ideal linear shift
and 6.790 for the fitted target. These are predictions before projection
onto available filter responses. Refit on all inventory centres, round
coefficients to hundredths and cap target changes at 6 dB. The full fit
retained 65% of the derivative. A second fit produced identical JSON.

## MIDI implementation

* Keep all original notes, pitch events and timestamps. Probe every
  12 ms near vowel centres when the original CC53 reaches at least 70%
  of depth. Sample the rendered preview five milliseconds into the step.
* Consider the original setting, dry playback and 78 combinations of
  cutoff 64 through 112 in steps of four, resonance 18, 34 or 46 and
  depth 12 or 24. Model the complex dry/wet response relative to the
  base BP12 at cutoff 104, resonance 12 and depth 8. Compare mean
  spectral changes over each group with a 0.04 squared dB penalty for
  switching. This steady-state approximation ignores varying power
  inside a band and filter transients.
* Scale existing CC53 values. Insert CC80 and CC81 only into free
  serial slots after 30 ms dry or before the first wet gesture. Group
  gestures without room for retuning. Restore the patch before each
  streaming block ends. With no reset space, keep the last group on
  the original setting. The BP12 recurrence and ramps are still Python
  approximations pending hardware qualification.
* Optional gain compensation compares integrated power before and after
  filtering over existing CC2 intervals with 9 ms margins, a 2.5 ms
  offset and a bounded gain ratio of 0.8 to 1.25. Preserve the first
  and final CC2 values. Bvoice24 additionally scales CC2 excursions
  around 80 to 159% as in [word contrast](word-contrast.md).

## Development and listening

Generate all MIDI from the 32 development texts alone. For paired
comparisons reuse wheelsoft's alignment on the new CPU renders, after
checking the MIDI events. The word columns are signed changes in mean
absolute error across 859 words, in dB. The vowel column uses 559
matched centres and the same level-centred analysis as calibration.

| Run | Vowel change | Word spectral change | Body level change |
|---|---:|---:|---:|
| Dilate24, derivative only | −0.062 | −0.015 | +0.017 |
| Bend24, fitted target | −0.106 | −0.019 | +0.052 |
| Bmatch24, fitted with gain match | −0.106 | −0.019 | +0.002 |
| Bvoice24, gain match and contrast | −0.106 | −0.019 | −0.184 |

Bvoice24 changed 19,660 CC2 and 6,126 CC53 values. It added 829 CC80
and 768 CC81 messages. All other channel events matched. It improved
352 vowel centres and worsened 207. Mean distance fell by 0.235 dB on
171 upward bends of at least a semitone and 0.047 on 121 downward bends.
Giving passages equal weight, spectral error fell in 27 of 32, with
a mean change of −0.018 dB. The descriptive 95% bootstrap interval is
−0.023 to −0.013 using 5,000 passage resamples from this chapter.

With fresh alignments, all variants below have median word duration
error 30 ms and six new gaps above 35 ms. Bbase24 transfers the same
fitted profile and gain controls to rounded, without wheel correction.
The small differences in gap counts and pitch within each pair can
arise from alignment or pitch tracking.

| Run | Median Mel dB | Pitch cents | Word pitch correlation | Weak joins | Impulse flags / boundary |
|---|---:|---:|---:|---:|---:|
| Rounded | 7.29 | 138.57 | .627 | 20 | 146 / 21 |
| Bbase24 | 7.29 | 138.57 | .626 | 20 | 149 / 22 |
| Wheelsoft | 7.33 | 136.75 | .647 | 24 | 145 / 19 |
| Bvoice24 | 7.30 | 136.75 | .648 | 24 | 141 / 19 |

Keep Bvoice24 for further prosody comparisons. On 06-0009 the change
in “seek” is subtle. The missing 290 ms pause after “out” dominates
the contrast to Cori. In 06-0087 “we found the tree” still sounds
segmented. “He” in 06-0020 and “I” in 06-0073 have higher spectral
error. The opening of “he came” is still hard. In 06-0053 there is an
abrupt transition around “domestic circle”. Neither the new queen
prompt nor “quiet streets” reaches natural narration.

Bvoice24 uses 29,999,399 bytes including metadata and catalogue reserve.
All 2,880 addresses passed bank replay. Hybrid playback matched all
12,590,948 CPU frames. The 21 streaming blocks produced identical
replay with 32 ms minimum headroom after startup. A second compilation
matched all 32 SMFs and CPU renders byte for byte. Independent readings
remain sealed.

## Reproduction

Use calibrate_search from [audio search](voice-search.md), variation from
[holds](holds.md) and evaluate_rhythm from [rhythm](rhythm.md). Reuse
the rounded and wheelsoft development results. Use fresh paths for new
runs.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
calibrate_search wheelsoft
python "$s/fit_bend_filter.py" "$w/wheelsoft" "$w/wheelsoft-fit" "$w/bend-filter.json"
names=(dilate24 bend24 bmatch24 bvoice24 bbase24)
for name in "${names[@]}"; do
    source=wheelsoft
    if [ "$name" = bbase24 ]; then source=rounded; fi
    params=$(python - "$w/bend-filter.json" "$name" <<'PY'
import json,sys
name = sys.argv[2]
model = {} if name=="dilate24" else json.load(open(sys.argv[1]))
model["limit"] = 24
params = {"bend_filter":model}
if name in ("bmatch24","bvoice24","bbase24"):
    model["match_gain"] = True
if name in ("bvoice24","bbase24"):
    params["cc_scale"] = [8,159]
print(json.dumps(params))
PY
)
    variation "$source" "$name" "$params"
done
evaluate_rhythm 32 wide "${names[@]}"
for name in "${names[@]}"; do
    source=wheelsoft
    if [ "$name" = bbase24 ]; then source=rounded; fi
    b="$w/$name-wide"
    python "$s/compare_book.py" "$b/clips" "$w/$source-wide/audit/grids" "$b/fixed"
    python "$s/measure_bend_filter.py" "$w/$source" "$w/$source-wide" "$b"
done
python tools/check_bank.py "$w/bvoice24"
python tools/benchmark_synth.py "$w/bvoice24" "$w/bvoice24-wide"/*.mid
python "$s/check_stream.py" "$w/bvoice24" "$w/bvoice24-stream" --long-first --prose
```
