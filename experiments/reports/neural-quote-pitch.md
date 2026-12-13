# Quote pitch relative to the narrator

Use the same four-book inventory and measured vowel pitch cache as
[upper register](neural-upper.md). Pair each quote with a preceding
narrator turn in the paragraph when available, otherwise with the
following narrator turn. Skip isolated quotes and inline single-word
quotes without punctuation. Require measured pitch for both sides.
Reject duplicate inventory keys. Fit 857 pairs and select on 335
pairs from chapter numbers congruent to four modulo five. Of the 1,192
pairs, 324 quoted turns have a lower median than their anchor and 80
have a lower 90th percentile.

Predict the quoted median and 90th percentile relative to the measured
narrator median in units of 300 cents. Fit a 64-unit MLP with AdamW .003,
gradient norm cap one, dropout .3, and seeds 811–813. Point predicts the
median using pinball loss. Interval predicts the .15, .5 and .85
quantiles, with a .15 penalty on crossings. Compare 24 structural
inputs, 792 with frozen BERT over the quote, and 1,560 including the
context pool. The first cue records whether the anchor precedes the
quote. The 18 CUDA fits took 0.9–1.7 seconds per three seeds.

| Model | Inputs | Selected steps | Inner relative median / upper MAE, cents |
|---|---:|---:|---:|
| Fit medians | | | 272 / 321 |
| Point | 24 | 120 | 243 / 285 |
| Point | 792 | 60 | 258 / 290 |
| Point | 1560 | 60 | 237 / 275 |
| Interval | 24 | 240 | 246 / 284 |
| Interval | 792 | 60 | 257 / 294 |
| Interval | 1560 | 120 | 236 / 268 |

The selected Interval's empirical coverage is .58/.60 on the nominal
.70 interval. Use this width for damping, with no claim of calibration.
At inference replace the measured anchor with the reader's text-derived
pitch median. Match quoted register and range with a .65 blend. For
Interval divide this blend by the interval width in units of .8 when
wider than that. Limit the range multiplier to .65–1.6 and shift to
−415/+519 cents, smooth over five frames and cap upward commands at
540 Hz. Use the existing extended acoustic decoder and the same word
and phone durations.

Freeze all candidate WAVs before inspecting recordings. The 26
development passages provide 37 quotes with at least four voiced vowel
frames in both spans and all arms. A second panel has 25 quotes from
15 calls in chapter fold four. Only the new head is out of fold there.
The base reader has seen those chapters.

| Panel / model | Absolute median / q90 MAE | Relative median / q90 MAE |
|---|---:|---:|
| Development / Inverted | 202 / 186 | 205 / 206 |
| Development / Point | 217 / 208 | 188 / 209 |
| Development / Interval | 207 / 188 | 188 / 201 |
| Internal calls / Inverted | 310 / 321 | 343 / 398 |
| Internal calls / Point | 257 / 287 | 251 / 296 |
| Internal calls / Interval | 280 / 279 | 300 / 335 |

On the development panel the interval model's paired interval for
mean error over the four values spans −26 to +15 cents. The internal
call group improves, but development evidence is mixed. In 05-0055-8
relative delivery improves. In 211-0030-607 Point projects too much
pitch into “my god” and the following question. Eight modern prompts
and CPU full and streamed output were rendered. Direct listening was
unavailable. Keep the head experimental.

```sh
. local/env.sh
p=local/quote-pitch-replay
mkdir "$p"
python -m experiments.neural.quote_pitch_trials "$p/fit" local/register local/upper
python -m experiments.neural.quote_pitch_eval "$p/render" "$p/fit"
```
