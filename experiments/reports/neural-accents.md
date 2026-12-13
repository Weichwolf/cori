# Stressed vowels and sentence melody

Keep [Duet](neural-melody.md) as the default. Local 325 improves the pooled
pitch median slightly. The second seed ties the baseline and neither improves
the average passage. The most consistent gain is in the height of vowel peaks.
The fall after the peak gets worse. The [question experiment](neural-questions.md)
motivated measuring both separately.

## Training

Cache frozen Duet log pitch, voice probability and energy on 4,382,011 mel
frames using aligned durations. Use 21,036 complete inventory clauses for
training and 687 on tracks 5, 110, 211 and 326 for validation. Predict a
pitch residual from those three signals, the text and clock features and
12 lexical stress cues. The new network uses four width-64 temporal blocks
with dilations 1, 2, 4 and 8 and a zero-initialized output, 105,409 parameters
in total. It changes only the pitch passed to the mel decoder.

Train each variant with seeds 325 and 326 for 1,500 steps on RTX 3060.
Use about 8,192 frames per update, BF16, AdamW and cosine decay from .001
to .00008. Each fit took about 9–14 seconds after preparation. Peak allocated
GPU memory including preparation was 1,642 MiB in the plain and spread rerun.
Check every 250 steps. Select by adding all-frame and nucleus pitch MAE,
half the peak MAE and the release MAE, all in cents.

- Plain minimizes absolute log pitch error on voiced frames.
- Motion adds interval errors ending on a potential accent at lags 3, 7 and 13.
- Range adds the error in absolute interval size at each pair.
- Spread adds a batch penalty on the difference of mean absolute intervals
  clipped at about 693 cents. This preserves more pitch variation.
- Local reuses Spread weights. At inference subtract the voicing-weighted
  31-frame moving average of the correction to preserve slower phrase changes.

On 1,415 validation nuclei, sample seven positions over vowels lasting at
least seven frames with voiced samples at those positions. Include unambiguous
dictionary primary vowels and single-vowel content words. Peak time error
uses the fraction of the vowel duration. Release is the fall from the maximum
to the last sample. Reference mean span is 263 cents. F0 tracking occasionally
shows octave-sized jumps. The acoustic validation clock gives an advantage
unavailable in actual playback.

| Model | Step | All voiced MAE | Nucleus MAE | Peak MAE | Peak timing | Release MAE | Mean span |
|---|---:|---:|---:|---:|---:|---:|---:|
| Duet | | 151.02 | 154.21 | 152.07 | 18.0% | 115.67 | 248 |
| Plain 325 | 1500 | 150.73 | 152.63 | 153.41 | 17.0% | 110.92 | 213 |
| Motion 325 | 1250 | 149.85 | 152.03 | 154.18 | 16.7% | 108.80 | 203 |
| Range 325 | 1250 | 149.99 | 152.14 | 153.87 | 16.8% | 108.35 | 204 |
| Spread 325 | 1500 | 150.63 | 152.66 | 150.48 | 16.4% | 112.17 | 250 |
| Spread 326 | 1500 | 150.08 | 151.81 | 149.39 | 16.6% | 112.95 | 253 |

At steps 250, 750 and 1500, Spread 325 gave 154.68, 153.86 and 152.66 cents
on nuclei. Repeating training reproduced the curve to rounding. Full precision
validation after local filtering gave 149.88 and 149.89 cents on all voiced
frames against 151.01 for Duet. Mel MAE rose from .6846 to .6863 and .6864.

## Playback

Freeze text-only readings before alignment against the chapter-six development
recordings. All 859 words matched with a median absolute duration error of
30 ms. Compare the pooled pitch median with the mean change in the 32
passage medians. The last column counts passages with lower pitch error.

| Model | Mel dB | Pitch cents | Mean change cents | Wins |
|---|---:|---:|---:|---:|
| Duet | 5.44 | 101.87 | | |
| Motion 325 | 5.41 | 103.70 | +4.02 | 12 |
| Range 325 | 5.41 | 103.39 | +2.90 | 13 |
| Spread 325 | 5.42 | 104.96 | +2.95 | 14 |
| Spread 326 | 5.43 | 103.70 | +4.37 | 11 |
| Local 325 | 5.43 | 100.39 | +1.43 | 16 |
| Local 326 | 5.46 | 101.87 | +0.49 | 13 |

The paired passage bootstrap interval for Local 325 is −0.63 to +3.75 cents.
Check pitch again on the actual WAV files with Praat at 10 ms intervals.
Keep vowels with at least seven fully voiced frames in every version of
the joint alignment. Match the word index, spelling, number of vowels and
stress position. The selected sets differ slightly between alignments.

On 223 common nuclei Spread 325 reduces mean absolute peak timing error from
15.17% to 13.15% of vowel length and the pitch error after centering each
vowel from 53.13 to 51.69 cents. Absolute pitch error increases from 146.95
to 149.58 cents. On 224 common nuclei Local 325 and 326 reduce peak height
error from 142.77 to 139.95 and 138.17 cents and expand mean span from 210
to 223 and 226 cents against 249 recorded. Release error rises from 119.58
to 129.33 and 128.40 cents. The next experiment should train against predicted
phone durations and model phrase pitch separately from the vowel release.

## Listening

In anonymous active-level matched pairs on six new passages, I slightly
preferred Spread 325 on update, behind, centre and refund, Duet on Monday
and neither on laptop. Reusing the prompts with Local 325, I weakly preferred
it on behind, centre and Monday. The other three were close. These are
single-listener impressions on increasingly familiar material. The ending
of “wasn't” sounds clipped and the vowel in “cursor” sounds wrong in both
versions. No obvious clicks, loops or new pauses.

In original-first comparisons, Spread 325 improved pitch error most on 0028
but both it and Local 325 run past the audible break after “yourself”.
On 0020 the weak boundary after “friend” sounds hurried. On 0102 the
synthetic phrasing after “nurses” lacks the original reset. The original
has clearer articulation, stronger changes of pace and a more open sound.

## Reproduce

After the [lab rebuild](../../docs/control-lab.md), use new folders under local/.

```bash
. local/env.sh
w=local/cori-speech
a=local/accents
python -m experiments.neural.accent_trials "$w" "$a"
python -m experiments.evaluation.reading_validation "$w" "$w/duet/attention.pt" "$a"/{spread325,local325,local326}/attention.pt
for m in motion325 range325 spread325 spread326 local325 local326; do
  python -m experiments.evaluation.reading_trials "$a/$m/attention.pt" "$w/test-$m"
done
for group in first spread local; do
  case "$group" in
    first) runs=(motion325 range325) ;;
    *) runs=("${group}325" "${group}326") ;;
  esac
  out="$w/accent-$group"
  python -m experiments.evaluation.reading_alignment "$out" "$MFA_ROOT_DIR/pretrained_models" \
    "$w/test-duet" "$w/test-${runs[0]}" "$w/test-${runs[1]}"
  python -m experiments.evaluation.paired_readings "$out" test-duet
  python -m experiments.neural.accent_playback "$out"
done
for m in "$w/duet" "$a/spread325" "$a/local325"; do
  python -m experiments.evaluation.modern_readings "$a/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-accents.json
done
python -m experiments.evaluation.listening_pairs "$a"/new/{duet,spread325}/attention "$a/pairs" --seed 3823739915313077380
python -m experiments.evaluation.listening_pairs "$a"/new/{duet,local325}/attention "$a/local-pairs" --seed 16921733894581060895
```
