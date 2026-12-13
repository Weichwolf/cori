# Preserving pitch in conditional flow matching

Keep Sentence Mark as the default. Training a flow with recorded pitch
resolved the large loss of pitch control in the [first flow trials](neural-dynamics.md).
Longer training improved the distribution of spectral energy. Listening
still gives little reason to replace the reader.

## What the flow learns

Use the same 21,036 intact training and 687 held units, seeds 435 and 436,
width 192, half-temperature sampling and optimizer as in the first trials.
Compare a fresh run of the unconditioned model with two ways to condition
the velocity network. Append 64 Gaussian responses centred uniformly from
−3.6 to 3.6 on the 5 log(F0 / 194 Hz) scale, width .14, multiplied by
four times the voicing probability. Predicted uses the parent predictions
throughout. Teacher uses measured F0 and binary voicing on training units
only. All validation and playback use predicted pitch and voicing. In
particular the teacher cache is zero on held units. As before, aligned
validation uses phone times and omits the word pitch residual. Free
reading gets all durations and pitch from text.

Full updates all 80 mel bands. Upper retains bands 0–20 and linearly
increases the update to full strength at band 40. Both use the same
weights. Conditioning adds 12,288 parameters for a total of 1,650,512.
On the RTX 3060, 1,500 steps took 12–13 seconds and 6,000 steps took
49 seconds per fit, excluding cache preparation and full validation.
Peak allocated tensors reached 1,477 MiB with the shared pitch cache.
Long fits used a fresh cosine schedule. Quick Teacher magnitude error
at 1,500, 3,000 and 6,000 steps was .829, .798, .784 for 435 and
.809, .804, .779 for 436.

## Results

Each cell lists seed 435 then 436. The first two metrics are mean aligned
log magnitude and movement errors as in the original trials. The last
column measures the median of per-sentence median absolute errors between
the requested pitch contour and the rendered voiced audio on ten new
[contemporary texts](../protocols/modern-pitch-flow.json). It does not
measure agreement with Cori. The parent gives .712, .216 and 17.2 cents.

| Fit | Magnitude | Movement | Transfer cents |
|---|---:|---:|---:|
| No conditioning | .787 / .761 | .209 / .211 | 121.0 / 109.1 |
| Predicted Full | .768 / .751 | .211 / .214 | 75.0 / 67.1 |
| Predicted Upper | .738 / .730 | .219 / .220 | 22.3 / 21.5 |
| Teacher Full | .795 / .774 | .185 / .188 | 13.7 / 15.2 |
| Teacher Upper | .750 / .741 | .204 / .207 | 15.6 / 15.2 |
| Teacher Full 6,000 | .778 / .771 | .172 / .178 | 15.0 / 15.1 |
| Teacher Upper 6,000 | .742 / .740 | .196 / .201 | — |

For chapter six, freeze all 32 renders per candidate before reference
access. Use joint alignment with the parent separately for each budget.
All 859 words matched with 20 ms median absolute duration error.
The parent scored 5.20 dB in both alignments and 96.20 / 95.67 cents.
These passages are development data. The independent chapters remain sealed.

| Teacher Full | Transfer cents | Reference pitch cents | Mel dB | Paired mean mel change and 95% passage bootstrap interval |
|---|---:|---:|---:|---:|
| 1,500 step 435 | 13.97 | 98.95 | 5.29 | +.093 [.020, .166] |
| 1,500 step 436 | 13.89 | 97.84 | 5.25 | +.098 [.030, .170] |
| 6,000 step 435 | 13.71 | 97.56 | 5.20 | −.012 [−.077, .052] |
| 6,000 step 436 | 13.50 | 97.56 | 5.20 | +.012 [−.055, .080] |

At 6,000 steps seed 435 improved active power profile error from 2.552
to 2.304 dB on average, winning 27/32. The per-band level quantile
error fell from 1.974 to 1.784 dB, winning 32/32. These spectra ignore
time. Pitch spread remains narrow at 243 versus 307 cents median
within-passage standard deviation. Matching the predicted contour very
closely still leaves errors in the contour itself.

## Listening

I heard randomly ordered, level-matched pairs against the default on
the ten prompts. Repeated prompts and a single listener limit inference.

| Steps | Seed | Preferred flow | Pair seed |
|---|---:|---:|---:|
| 1,500 | 435 | 5/10 | 5252667056333623414 |
| 1,500 | 436 | 5/10 | 747133851980123356 |
| 6,000 | 435 | 6/10 | 17789087531899540588 |
| 6,000 | 436 | 5/10 | 16645206530763672983 |

I preferred Flow on the bus and window prompts throughout. It adds some
definition to the vowels, yet the exclamation still sounds restrained.
The bag question and Friday/Thursday contrast varied between fits.
In original-first triples the earlier register jump in 0073 was gone,
but the breath break after “secrecy” was shorter than Cori's. Both
short fits regressed most on 0087. Neither reader captures the strong
accent on “oak”. With the long 435 fit, “ten months” in 0010 was smoother
but still lacked the original's emphasis. In 0028 both versions ran through
the breath after “yourself”. No clicks or repeats stood out. I verified
byte-identical CPU replay of the mail prompt twice and listened to the
two-sentence CPU stream. The next experiment should target the placement
and strength of phrase accents before spending hours on flow training.

## Noun pronunciation

In 0015 I heard a reduced first syllable in “prospect”. The UK dictionary
ties two entries. Among nine training instances the aligner chose schwa
five times and LOT four times. I heard the full vowel in inventory clips
02-0021, 03-0033, 24-0050, 26-0101 and 224-0193, including three labelled
with schwa. The stress dictionary also places stress on the first vowel.
I preferred LOT on three of four new randomized pairs (seed
16134249065856832483). I preferred the reduced version on story.

Use LOT after a determiner with up to one intervening word for that
specific reduced dictionary entry. This is a local heuristic. Explicit
model overrides and other dictionary pronunciations take precedence.
All four new CLI readings matched the alternate dictionary WAVs exactly.
On rerender, 0015 changed audibly as intended, 0020 differed in one
sample by one PCM unit and the other 30 WAVs were identical. Both sides
scored 5.18 dB, 96.20 cents and 20 ms in their own joint alignment.
This pronunciation change followed the flow trials.

## Reproduction

Use the [lab environment](../../docs/control-lab.md). For exact pre-correction text
inputs use the pronunciation function from 3326705. For pair ordering
pass the seed above to experiments/evaluation/listening_pairs.py with the parent first.

```sh
w=local/cori-speech
python -u experiments/neural/flow_trials.py "$w/pflow-control" --widths 192
python -u experiments/neural/flow_trials.py "$w/pflow" --widths 192 --pitch teacher predicted
python -u experiments/neural/flow_trials.py "$w/pflow-long" --widths 192 --pitch teacher --steps 6000
prompts=experiments/protocols/modern-pitch-flow.json
python -m experiments.evaluation.modern_readings local/pflow-new/base attention --models "$w/punctS/selected" --pitch-transfer --prompts "$prompts"
python -m experiments.evaluation.reading_trials "$w/punctS/selected/attention.pt" "$w/test-punctfinal"
for s in 435 436
do
  for m in "$w/pflow-control/flow192s${s}t5" "$w/pflow/"*192s"$s" "$w/pflow-long/fullteacher192s$s"
  do
    python -m experiments.evaluation.modern_readings "local/pflow-new/$m" attention --models "$m" --pitch-transfer --prompts "$prompts"
  done
  python -m experiments.evaluation.reading_trials "$w/pflow/fullteacher192s$s/attention.pt" "$w/test-fullteacher192s$s"
  python -m experiments.evaluation.reading_trials "$w/pflow-long/fullteacher192s$s/attention.pt" "$w/test-longflow$s"
done
python -m experiments.evaluation.reading_alignment "$w/pflow-read" "$MFA_ROOT_DIR/pretrained_models" "$w/test-punctfinal" "$w/test-fullteacher192s435" "$w/test-fullteacher192s436"
python -m experiments.evaluation.reading_alignment "$w/pflow-lread" "$MFA_ROOT_DIR/pretrained_models" "$w/test-punctfinal" "$w/test-longflow435" "$w/test-longflow436"
python -m experiments.neural.colour_playback local/pflow-book "$w/test-punctfinal" "$w/test-fullteacher192s435" --seed 11999007785933065443
python -m experiments.neural.colour_playback local/pflow-longbook "$w/test-punctfinal" "$w/test-longflow435" --seed 16801119841290039623
python -m experiments.evaluation.modern_readings local/pflow-fixed neural --prompts experiments/protocols/modern-prospect.json
```
