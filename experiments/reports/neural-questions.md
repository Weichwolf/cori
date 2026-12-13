# Question contours

Keep [Duet](neural-melody.md) selected. Learning a short rise helped some
questions. The number of rises by itself was a poor indicator of naturalness.

## Controlled comparison

Freeze Duet. Predict a residual in cents before the neural mel decoder on the
last 16 voiced frames of each question. Count backwards on the predicted
voice clock, skip silence and taper the start. Fit one shared curve, three
curves grouped by first word (auxiliary, wh, other), or those curves plus
a slope per group for clause length. The length input ranges from +1
at three words or fewer to -1 at eleven words or more. These are simple
text cues. A leading conjunction or an earlier comma can change the class.

Use inventory clauses only. Exclude tracks 5, 110, 211 and 326 for validation.
375 of 384 training questions had enough predicted and recorded voiced frames.
Render each clause independently from words and punctuation. Compare on the
last 16 voiced frames at the mel rate, interpolating observed voiced F0
backwards from the end. This ignores timing differences and previous context.
Fit the residual heads with 150 full-batch Adam updates at .04 from zero,
smooth L1 loss in units of 300 cents, weight decay and a first difference
penalty on curves. Three heads fit in parallel. A full run including the
validation audio took 11.8 seconds on an RTX 3060.

Five folds by track modulo five cross-check the residual only. The frozen
reader has already seen training chapters. Errors are mean absolute cents
on predicted pitch before waveform generation. Movement compares the last
four frames with the first six of the window. Rises count movements over
100 cents. An earlier exploratory count using medians on a 100 Hz clock
found 41 rises among 91 auxiliary questions. The table uses a common mel
clock and means throughout.

| Head | All frames | Movement | Rises / 375 | Auxiliary frames | Auxiliary movement | Auxiliary rises / 91 |
|---|---:|---:|---:|---:|---:|---:|
| Recording | | | 101 | | | 42 |
| Duet | 221.74 | 315.78 | 6 | 262.28 | 392.10 | 1 |
| Common | 222.63 | 315.87 | 11 | 259.32 | 391.32 | 2 |
| Type | 220.52 | 315.42 | 36 | 258.17 | 388.81 | 28 |
| Type and length | 220.06 | 312.48 | 62 | 252.84 | 384.03 | 36 |

## Listening decision

Audition only the auxiliary rows of the length model. The full head missed
every wh rise and worsened frame error for the other group. Use active RMS
matching and anonymous order. The new dialogue suite contains six changed
pairs and three byte-identical controls. In one personal pass I preferred
the extra lift on “version” and “blank”. Duet sounded more relaxed on
“online” and the recording exchange. The tag was a weak preference for Duet.
The long train question sounded tied. No obvious clicks or repetitions.
A higher note could sound strained and both voices still smooth over stress.

Only four of 16 validation questions started with an auxiliary. Freeze
both renders before reading the audio. In each q file the original comes
first, then the anonymous pair. Both long readings sounded alike and missed
Cori's changes of pace, particularly on “enthusiasm”. The new rise on
“mechanisms” overshoots the nearly level ending. The original has an audible
breathy release. On “hide”, Cori's vowel reaches about 393 Hz before falling
to about 170 Hz. Both synthetic voices sound subdued. The new one lifts
slightly but misses the peak and release. The reference cut includes a
fragment of preceding speech. The sample is too small for reliable ranking.

Next measure accent height, alignment and release over the whole stressed
syllable in context. A single endpoint can label a prominent rise and fall
as a steep fall. Preserve the current CLI until gains transfer to new prose.

## Reproduce

After the [Duet rebuild](../../docs/control-lab.md), use fresh output folders under
local/. The optional listening seed fixes the validation pair order.

```sh
. local/env.sh
w=local/cori-speech
python -m experiments.neural.question_trials "$w/duet" local/questions --listen-seed 141
for m in "$w/duet" local/questions/aux; do
  python -m experiments.evaluation.modern_readings "local/new-questions/${m##*/}" attention \
    --models "$m" --prompts experiments/protocols/modern-questions.json
done
python -m experiments.evaluation.listening_pairs local/new-questions/{duet,aux}/attention \
  local/question-pairs --seed 1782391171486802626
./cori.py attention "Are we online?" --models local/questions/aux -o local/online.wav
```
