# How much expression can the existing decoder reproduce?

Keep Inverted. Correct word pitch has considerable value in reconstruction,
especially on shouted speech. Learning relative pitch from text alone was
less successful.

## Training-only ablation

Take the first 64 hash-ordered [cadence training passages](neural-cadence.md)
and freeze their baseline controls and WAVs. Each passage spans at least
two complete punctuation units. Exclude the validation tracks. Use the
recording only in offline tools for this experiment. Nothing in the CLI
loads these targets or the reconstructed audio.

- Time redistributes each recorded speech duration among predicted phones
  in proportion to their predicted lengths, with at least two frames per
  phone. Interpolate the existing prominence offsets by phone phase.
  Preserve all gaps. The new clock can affect predicted acoustics.
- Pitch maps recorded voiced frames by relative voiced rank in each word,
  retaining the reader's voicing decisions. Add the difference to the
  pitch control before mel synthesis, limited to ±693 cents and smoothed
  over five frames.
- Level corrects relative word RMS after decoding with up to 10 dB gain
  in either direction and a 50 ms smoothing window. Recompute the required
  gain for each combination.

Use the book comparison's 26 level-normalized mel bands and 12 time points
per word, on known word clocks. These results use training material and
known clocks, so they cannot establish performance on unfamiliar text.
Median errors cover 1,840 words, 11,464 commonly voiced points and 1,776
adjacent level changes. Colour is the RMS difference between passage mean
spectra, giving each word equal weight. It measures spectral shape.
It cannot establish speaker identity.

| Recorded controls | Mel dB | Pitch cents | Duration ms | Relative dB | Adjacent change dB | Colour dB |
|---|---:|---:|---:|---:|---:|---:|
| None | 5.332 | 111.73 | 19.03 | 1.54 | 1.99 | 1.117 |
| Level | 5.333 | 111.73 | 19.03 | .07 | .10 | 1.119 |
| Pitch | 5.071 | 23.88 | 19.03 | 1.43 | 1.85 | .997 |
| Pitch and level | 5.070 | 23.88 | 19.03 | .06 | .09 | .999 |
| Time | 5.304 | 110.31 | 2.79 | 1.52 | 1.96 | 1.172 |
| Time and level | 5.302 | 110.31 | 2.79 | .07 | .10 | 1.174 |
| Time and pitch | 5.042 | 23.88 | 2.79 | 1.41 | 1.89 | .997 |
| All three | 5.027 | 23.88 | 2.79 | .06 | .10 | .996 |

With timing and gain fixed, average the desired pitch correction within
successively smaller groups before applying it. On 11,444 common voiced
points, median error fell from 111.73 cents to 103.39 for one passage
offset, 93.60 for clause offsets, 47.43 for word offsets and 23.88 for
the full contour. The word correction improved mean pitch error in all
64 passages and mean spectral distance in 63. Even a perfect transfer
of the measured controls leaves pronunciation, phonation, the breath
track and within-word timing under model control.

I listened to the original followed by five anonymous synthetic readings
on six cases, matched by active level. I preferred the combined transfer
on 226-0002-8, 315-0015-5 and 316-0017-11. The last was the largest
measured gain. The pitch and timing made “Here somebody!” sound like a
call and the transition back to narration sounded much closer. The
original still had more vocal force. On 214-0080-7 I preferred timing
alone. On 19-0050-9 and 19-0015-7 I preferred the unchanged reading.
“Three” sounded close to “free” despite a correct dental fricative in
the controls. This is a small subjective sample with two cases chosen
after scoring. The gains vary strongly by sentence.

## Learning word emphasis

Reuse the [peak experiment](neural-peaks.md) cache and the 128-channel
sentence Transformer. Fit 9,559 inventory sequences with seeds 581–584
and measure 311 development sequences. Keep the original smooth L1
and 1.6 spread loss. Step adds .7 times smooth L1 on changes between
adjacent word means. Clause adds the same term on differences from
the clause mean. Both require comparable voiced halves and mask padding.
Run twelve epochs, choosing the smallest mean seed MAE plus .6 times
spread error. Put the fitted ensemble into Inverted. No recorded control
is present at inference. Freeze all four readers on 64 development
passages before [scoring the WAVs](neural-reliability.md).

| Model | Mean seed MAE at 0 / 1 / 2 / 4 / 8 / 12 | Epoch | Audio MAE | Spread | Step error | Clause error |
|---|---|---:|---:|---:|---:|---:|
| Inverted | — | 4 | 161.88 | 215.75 | 156.86 | 115.13 |
| Plain | 164.01 / 163.11 / 163.24 / 163.03 / 163.66 / 166.26 | 4 | 161.42 | 217.59 | 157.80 | 115.97 |
| Step | 164.01 / 162.24 / 163.09 / 161.98 / 162.65 / 164.22 | 4 | 160.67 | 211.46 | 155.58 | 114.31 |
| Clause | 164.01 / 162.38 / 163.15 / 164.76 / 164.03 / 164.46 | 12 | 160.48 | 215.25 | 157.98 | 114.99 |

Units are cents. At the 85 Hz floor, 3,503 word halves were common.
Original spread was 271.64. The paired 95% passage bootstrap interval
for pitch MAE change was −2.87 to +.49 for Step and −4.42 to +1.63 for
Clause. Step worsened absolute spread error by 5.14 cents. Neither
model reliably improved the measure it was designed to optimize.

I heard all twelve anonymous fresh pairs for each candidate. Step won
five against four with three ties. Clause won two against eight with two
ties. “Wait for me!” still sounded restrained. No clear clicks or loops.
On matched historical audio the emphasis on “house” was weak on the
Step gain (211-0029-0). The question about intelligent mechanisms felt
rushed on the regression (211-0021-10). On the Clause gain (211-0031-8)
the gap after “What hasn't?” remained far too short. The regression
(211-0007-7) lacked the original's audible breaths and the changes of
pace around “swaying and writhing”. Clause also rendered on CPU.

A directory collision interrupted saving the first Clause fit. Repeating
with the same seeds changed the epoch choice. Use separate directories
and a fixed clause reduction order. Even with this change two ordinary
GPU runs selected epoch 12 with different tensors. The table uses the
first of those two runs. Ordinary fits took about 4–5 seconds per seed
and 998 MiB on the RTX 3060. Two separate four-seed Clause runs with
the optional deterministic mode both selected epoch 4 and produced
bit-identical pitch weights. They used math attention, 1,073 MiB and
about seven seconds per seed. The deterministic ensemble had only 199.64
cents of predicted sentence spread and was a reproducibility check only.

## Rebuild

Follow the [lab setup](../../docs/control-lab.md) through Inverted. Use fresh folders.

```bash
p=local/oracle
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.oracle_data "$p"
python -m experiments.neural.oracle_render "$p"
python -m experiments.neural.oracle_score "$p" --seed 163018
python -m experiments.neural.oracle_scale "$p"
python -m experiments.neural.oracle_score "$p" --scales
python -m experiments.neural.word_contrast "$p/models"
python -m experiments.neural.cadence_data "$p/valid" --models "$w/inverted" "$p/models"/{plain,step,clause}
python -m experiments.neural.reliable_score "$p/valid" inverted plain step clause
for m in "$w/inverted" "$p/models"/{step,clause}; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-word-contrast.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,step}/attention "$p/ab-step" --seed 5615060570469233676
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,clause}/attention "$p/ab-clause" --seed 17606400635643388004
python -m experiments.neural.word_contrast "$p/repeat" --modes clause --deterministic
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'She had opened the right file on the wrong computer.' --models "$p/models/clause" -o "$p/cpu.wav"
```
