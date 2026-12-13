# Questions, exclamations and verb-first reporting

Retain [Ending](neural-cadence.md) for pitch. Select the new level model
for short verb-first attributions such as “said the driver”. It learns
from the same four inventory books. The new checkpoint leaves other
attributions on the [existing model](neural-relative.md).

## Sentence contours

Freeze Ending controls and WAVs for 679 training passages containing a
question or exclamation. Extract mean log pitch on voiced halves of words
in the rendered and recorded clocks. Require at least two voiced frames
on each clock and two usable halves per sentence. Keep sentence context
across clause breaks. When the final word is quoted, join the spoken parts
and exclude unquoted reporting words. An initial screen included 34
interleaved reporting phrases in training and two in validation. Discard
those fits and repeat with the quote mask. The corrected split has 716
training sentences with 5,048 words and 197 inner sentences with 1,347
words (first SHA256 byte of clip ID below 51). Recorded clocks are targets
only. The frozen parent has already trained on these chapters.

Curve predicts five pitch offsets interpolated over normalized word
positions. Word and Wide predict two per word. All see auxiliary, wh or
other opening, length, short sentence, question, exclamation and quotation
flags. Word variants also see lexical categories and sentence position.
Use one SiLU layer, zero initial output and a 173-cent tanh bound. Fit
smooth L1 on voiced pitch in semitones with beta 0.5. Spread adds 0.8
times smooth L1 on the difference in sentence pitch standard deviation.
Use AdamW at 0.012, gradient norm capped at one and full batches. Exclude
padding. Select the step minimizing inner pitch MAE plus half the spread
MAE averaged across seeds 511–514, then refit on both splits. Average the
four predictions. Each screen took 0.81–1.60 seconds per four fits on the
RTX 3060 with 37–70 MiB allocated after preprocessing. The corrected
experiment used 24 screening fits and 24 refits.

| Model | Width | Step | Inner pitch MAE, cents | Spread MAE, cents |
| --- | ---: | ---: | ---: | ---: |
| Ending | | 0 | 224.28 | 80.61 |
| Curve | 24 | 15 | 222.46 | 82.25 |
| Curve Spread | 24 | 15 | 223.99 | 79.91 |
| Word | 24 | 15 | 221.87 | 83.69 |
| Word Spread | 24 | 5 | 223.15 | 81.13 |
| Wide | 80 | 40 | 221.68 | 84.08 |
| Wide Spread | 80 | 5 | 223.14 | 80.84 |

Wide Spread inner pitch MAE at steps 0/5/15/40/100 was
224.28/223.14/224.24/223.90/228.36 cents. Longer training did not help.

Freeze all four readings from text before comparing to the original on
23 validation passages. Average shared half errors within each sentence
and then across sentences. Onset uses the first shared voiced half.
Timing is unchanged, with mean absolute word error 40.0 ms here.

| Mean error in cents | Ending | Curve Spread | Wide | Wide Spread |
| --- | ---: | ---: | ---: | ---: |
| All 30 sentences | 237.62 | 236.55 | 234.71 | 234.37 |
| 16 questions | 228.11 | 231.04 | 229.00 | 228.58 |
| 14 exclamations | 248.50 | 242.85 | 241.24 | 240.98 |
| 20 quoted | 256.47 | 255.44 | 251.54 | 251.27 |
| 10 unquoted | 199.93 | 198.76 | 201.04 | 200.57 |
| Onset | 270.63 | 270.71 | 272.76 | 271.47 |
| Spread | 67.60 | 71.11 | 67.13 | 69.57 |

The paired 95% interval for Wide Spread minus Ending is −6.34 to +0.18
cents over 10,000 passage resamples. Mean within-sentence pitch deviation
was 247.83 cents in the recordings, 227.88 for Ending and 227.40 for Wide
Spread. The small sample and reused chapters limit inference.

I heard little separation in twelve anonymous contemporary Wide Spread
pairs. “Wait!” lacked urgency, “My mother's ring?” lacked a whisper and
“I thought, I really thought” sounded rehearsed. Four controls without
question marks or exclamations were identical, including “I miss him”.
In matched audiobook excerpts both readings lacked the grief in “How
can I see so noble a creature” and the surprise in “What has happened?”.
The pause after “What hasn't?” was 418 ms against 1,570 ms recorded.
The book has no blank line there. The original speaker drops into a much
lower register. The pitch experiment leaves timing unchanged. I also
heard the improved and regressed examples about Reuben and the sledge.
Neither difference justified changing the default pitch model.

## Reporting levels

Use the frozen Attribution waveforms for 786 mixed training passages.
Find transitions out of a quotation at a comma, question or exclamation,
followed by said, cried, replied, continued, shouted, exclaimed or asked.
Keep the verb and one subject word, or two for a determiner and noun.
This heuristic can truncate complex subjects. It requires double quotes.
In streaming, keep the phrase with a quoted question or exclamation
when the next two words identify a likely match before a newline.
Full playback and streaming share the same level adjustment.

Predict the recording minus synthesized word-level difference relative
to the last two quoted words (one if necessary). There were 297 matches
including 55 inner examples. Mean corrections were −5.53 and −5.03 dB
on the first two words. Fit the existing bounded Relative network with
verb-first features and seeds 521–524. Inputs are an active flag, three
punctuation indicators, two-word flag, pronoun flag, said flag and scaled
length. Smooth L1 beta 2 dB, AdamW at 0.015, full batches. Average four
refits at the selected step and limit corrections to −7 through 0 dB.
Combine with the existing gain envelope and smooth over 50 ms. Twelve
fits and four refits took 2.08 seconds and 17.54 MiB on RTX 3060.

| Width | Inner word MAE at 0 / 10 / 25 / 50 / 100 steps in dB |
| --- | --- |
| 4 | 5.367 / 3.056 / 2.242 / 2.145 / 2.144 |
| 16 | 5.367 / 2.153 / 2.210 / 2.139 / 2.139 |
| 64 | 5.367 / 2.396 / 2.182 / **2.099** / 2.124 |

Freeze both arms of 30 mixed validation passages before scoring. Only
three phrases match, all in one chapter. Compare the mean reporting level
relative to the preceding quoted words. Absolute error fell from 3.19 to
1.70 dB. The evidence is narrow.

| Phrase | Recorded dB | Ending dB | Inverted dB |
| --- | ---: | ---: | ---: |
| said he | −7.57 | −3.51 | −8.30 |
| replied the stranger | −1.10 | −0.59 | −5.27 |
| continued he | −7.27 | −2.30 | −7.07 |

I heard a closer balance on “said he” and “continued he”. The stranger
was too quiet. I preferred Inverted on 10 of 12 new anonymous pairs,
including “said my sister” and “asked the guard”. I preferred Ending
on “said John” and the empty box. Two controls were identical.
One listener, short clips. CPU and streamed readings were clear with
no audible clicks or loops. Streaming rendered 45.55 seconds in 8.29
seconds including startup. Cold first PCM took 4.30 seconds and median
warm first block 101 ms. Sample counts matched and peak block discrepancy
was below one PCM16 unit.

## Reproduce

Use the [lab setup](../../docs/control-lab.md) through Ending with fresh destinations.

```bash
w=local/cori-speech
python -m experiments.neural.expression_data local/express-train
python -m experiments.neural.expression_targets local/express-train
python -m experiments.neural.expression_trials local/express-train/targets.pt "$w/reactions2"
python -m experiments.neural.expression_data local/express-valid2 --models "$w"/{cadence-joint/ending,reactions2/{curveSpread,wide,wideSpread}}
python -m experiments.neural.expression_score local/express-valid2 ending curveSpread wide wideSpread
python -m training.fit.inverted_trials local/relative-train "$w/inverted"
python -m experiments.neural.transition_playback local/inverted-valid "$w"/{cadence-joint/ending,inverted} --inventory "$w/dash-joins"
python -m experiments.neural.inverted_score local/inverted-valid ending inverted
for panel in reactions inverted; do
  model=reactions2/wideSpread
  seed=12260851564291594037
  if [[ $panel == inverted ]]; then model=inverted; seed=6577588738179960395; fi
  for m in cadence-joint/ending "$model"; do
    python -m experiments.evaluation.modern_readings "local/$panel-new/${m##*/}" attention --models "$w/$m" \
      --prompts "experiments/protocols/modern-$panel.json" --corpus "$w/dash-joins/four-books/clips.json"
  done
  python -m experiments.evaluation.listening_pairs "local/$panel-new/ending/attention" "local/$panel-new/${model##*/}/attention" "local/$panel-ab" --seed "$seed"
done
cp "$w/inverted/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/inverted-stream --prompts experiments/protocols/modern-inverted.json
CUDA_VISIBLE_DEVICES='' ./cori.py neural '“Is this your ticket?” asked the guard.' -o local/inverted-cpu.wav
```
