# Does reducing high-frequency energy resolve the airy voice?

Keep the seed 853 anchor. The new projections reduce a signed spectral
bias on inventory chapters. I heard little difference in breathiness
and the word spectrum error rose on the Scarlet Letter comparison.

## Design

The explicit air layer in the reader blends noise only inside long quiet
pauses. To investigate the sound of speech, I compared the decoded text
prediction and recording on the first 100 fitting passages of the
[pitch-matched experiment](neural-vocos-pitch-matched.md). On matched
frames with voice logit above one, the highest two groups of ten Mel bins
averaged 0.87 and 1.14 dB above the recorded target. These are log amplitude
differences. A brighter spectrum need not imply noisier phonation.

Reuse its 395 inventory fitting passages and 99 chapter-disjoint validation
passages, with unshifted recorded targets at exactly matched phone positions.
The parent and reader clock remain frozen. Predict eight log magnitude changes
at 0, 250, 500, 900, 1500, 2500, 4200 and 7000 Hz. Interpolate linearly and
taper to zero by 8500 Hz. Fit eight biases alone or an affine readout of
the 512 Vocos backbone channels (4,104 parameters). Fold the changes into
the magnitude rows. Phase rows stay identical and inference cost is unchanged.

Reanalyze the synthesized waveform. Minimize level-adjusted absolute log Mel
error plus half the absolute error of the eight frame-centred band averages
on predicted voiced frames and .08 times the mean squared log gain. Use
AdamW, four passages per step and matching draws. Learning rates are .005
fixed and .0002 adaptive. The validation criterion omits the gain penalty.
All four select step 600 after 5.2–5.5 seconds each on an RTX 3060, excluding
cache preparation. The last column compares upper two bands to bands 3–5,
using predicted voiced frames. Log Mel errors use natural logs.

| Arm | Step 50 | 150 | 300 | 600 | Final voiced contrast bias (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | .75237 | .75237 | .75237 | .75237 | 1.19 |
| Fixed 1071 | .75175 | .75173 | .75165 | .75168 | .18 |
| Fixed 1072 | .75171 | .75171 | .75166 | .75170 | .19 |
| Adaptive 1071 | .75108 | .75066 | .75029 | .74979 | .03 |
| Adaptive 1072 | .75080 | .75082 | .75037 | .74982 | .20 |

## Reserved readings

Reuse two development panels. Freeze all five readers on both books
from text before scoring. Verify render hashes and compare the byte hashes
of the phone controls and gain envelopes, plus the output lengths.
The internal frame analysis and held word analysis use different clocks,
aggregation, sample rates and recordings. The latter comparison is more
representative of use on new text. Intervals below resample passages
10,000 times after averaging both seeds within each passage.

| Mean passage change vs parent in dB | Fixed [95% CI] | Adaptive [95% CI] |
| --- | ---: | ---: |
| Scarlet Letter Mel | +.059 [.050, .068] | +.065 [.053, .079] |
| Seacole Mel | +.038 [.031, .043] | +.035 [.027, .042] |
| Scarlet Letter strong HNR error | −.007 [−.012, −.002] | +.049 [.018, .088] |
| Seacole strong HNR error | −.002 [−.007, .004] | +.069 [.051, .089] |

Eight of nine Scarlet Letter passages scored (850 words, 610-019 lacks
a grid). All ten Seacole passages scored (1,356 words). Median word Mel
distances were 5.61 and 5.34 dB for the parent, 5.67–5.68 and 5.37–5.38
for adaptive. Median F0 errors stayed at 108 and 96 cents on 5,349 and
8,782 shared positions. Median duration errors stayed at 22 and 21 ms.
HNR coverage was 2,021/2,200 and 3,261/3,535 strong points. Median HNR
in Scarlet Letter dropped from 18.04 to 17.80 and 17.61 dB for adaptive
versus 19.70 in the original. The magnitude change also affects periodicity.

## Listening and playback

I compared the parent and both seed 1071 fits in shuffled order at matched
RMS on three new CPU readings. I heard no clear winner. The jump into
“Shall I save you a seat?” after “The first train leaves at seven” still
sounds abrupt. “She slid the envelope under the door and waited for a
sound” is clear but quite even. “Are you sure?” is high and thin, with
a long gap after “he whispered”. No clicks or loops stood out.
Each fitted model rendered 12.52 s in 2.21–2.22 s on one CPU thread
with cached assets. Sample counts agreed.

I also heard the first eight seconds at matched active levels in original,
parent and adaptive 1071 order, including both panels' largest absolute
errors and regressions. Both syntheses resemble the narrator but lack
her dynamic range. The original lifts “Not now” (622-033) and lingers
on “Pearl” (622-011). Both renders breathe more audibly in the first
and rush the second. On 719-025 “more ere” blurs and the pause after
“close” is short. On 719-012 I miss the emphasis on “gratuitously”.
The recordings differ from the print in places, including “dear” for
“my” and reversed word order in “a few more words”. Forced alignment
can overstate errors here. Both models spell the suffix of a numeric
ordinal aloud in 717-004. No listener comparisons were queued.

## Reproduction

Use the unmodified inventory cache and previously aligned panels from
the pitch-matched study. The cache includes unused shifted targets.

~~~bash
. local/env.sh
r=local/voiced-spectrum
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.voiced_spectrum "$p" local/vocos-pitch-matched/cache.pt "$r/fit"
models=(--model parent "$p")
for arm in fixed adaptive; do for seed in 1071 1072; do
    models+=(--model "$arm-$seed" "$r/fit/$arm-$seed.pt")
done; done
for stage in freeze score; do
 for entry in "scarlet scarlet-letter-v2 scarlet-letter scarlet-letter-vocos-pitch-matched local/vocos-pitch-matched/scarlet-scored" "seacole seacole seacole seacole-inverted-mel local/vocos-inverted-mel/seacole-scored"; do
    read -r name book edition protocol ref <<< "$entry"
    source=local/cori-speech/catalog-92/sources/$book
    options=(--edition "$edition" --protocol "experiments/protocols/$protocol.json")
    if [ "$stage" = freeze ]; then
        python -u -m experiments.evaluation.willows_panel "$source/book.txt" "$r/$name-frozen" "${options[@]}" "${models[@]}"
    else
        python -u -m experiments.evaluation.willows_score "$source" "$r/$name-frozen" "$r/$name-scored" "${options[@]}" --harmonics --mel-breakdown --aligned-reference "$ref"
    fi
 done
done
python -m experiments.evaluation.voiced_spectrum "$r"
~~~
