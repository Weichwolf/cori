# Sentence context for comma timing

Select the sentence Mark model at epoch 32 with seeds 425–428 on top
of [Blend](neural-breaths.md). Keep the previous handling of all other
marks and streaming tails. The most repeatable gain was in predicting
the length of a printed comma. The overall listening advantage is slight.

## Data and fit

Reuse the [printed gap inventory](neural-timing.md#printed-pauses). Require
word agreement with the alignment and retain zero gaps. Exclude reserved
chapters and use tracks 5, 110, 211 and 326 for validation. There are
17,828 training and 577 validation boundaries. Validation includes 404
commas, 42 semicolons, 3 colons, 109 periods, 11 exclamations and 8
questions. No recorded feature enters inference.

Lexical uses the original 148 values. Mark appends the frozen layer-eight
BERT vector of the punctuation token. Pair and Wide append the preceding
and following WordPiece too. Scale BERT features by .25. First use the
two adjacent clauses including their punctuation. Then extend the
window to the sentence boundaries on both sides, retaining intermediate
punctuation. For a period between sentences this includes both sentences.
Text stops at the clip edge. For very long input keep 510 tokens around
the target plus the two BERT delimiters.

Use one 64-unit hidden layer (192 for Wide), SiLU and .30 dropout.
Predict 33 bins at 50 ms spacing. Minimize squared CDF distance plus
.2 times cross entropy, with AdamW at .002, weight decay .05 and batches
of 512. Average probabilities across seeds and interpolate the median.
Select by validation comma MAE at epochs 1, 2, 4, 8, 12, 16, 24 and 32.
Each 32-epoch fit took 1.21–1.41 GPU seconds on the RTX 3060. Peak
allocated tensors reached 686 MiB, excluding feature extraction. Four
selected heads have 60,833 parameters each. BERT is shared with timing.

## Validation

Mean absolute error in milliseconds. The previous seed 321 scored
108.03 on commas and 343.94 on periods, although only its comma output
was used in playback.

| Context and features | Seeds | Comma at epochs 4 / 8 / 16 / 32 | Best epoch | Best comma | Period at that epoch |
|---|---|---|---:|---:|---:|
| Lexical | 423–424 | 116.56 / 112.83 / 111.24 / 110.33 | 32 | 110.33 | 338.07 |
| Adjacent Mark | 423–424 | 103.04 / 99.16 / 97.88 / 101.21 | 16 | 97.88 | 311.40 |
| Adjacent Pair | 423–424 | 99.03 / 98.05 / 101.38 / 108.70 | 8 | 98.05 | 331.58 |
| Adjacent Wide | 423–424 | 97.43 / 100.75 / 103.65 / 106.12 | 4 | 97.43 | 317.17 |
| Adjacent Mark | 425–428 | 102.24 / 98.69 / 98.13 / 98.21 | 24 | 97.93 | 315.14 |
| Adjacent Wide | 425–428 | 98.51 / 98.80 / 104.30 / 105.91 | 4 | 98.51 | 319.09 |
| Sentence Mark | 425–428 | 95.83 / 92.92 / 90.82 / 90.67 | 32 | 90.67 | 289.57 |
| Sentence Wide | 425–428 | 90.12 / 92.22 / 94.53 / 98.67 | 4 | 90.12 | 299.59 |
| Sentence Mark | 429–432 | 96.61 / 94.14 / 90.85 / 91.11 | 16 | 90.85 | 285.84 |
| Sentence Wide | 429–432 | 90.10 / 92.22 / 94.70 / 100.27 | 4 | 90.10 | 301.50 |

The selected model reduced validation comma P90 error from 234 to
201 ms. At a 35 ms cutoff added gaps fell from 44 to 36 and missed
gaps rose from 4 to 9. Longer training of Wide appears unwarranted.

## Free readings

Freeze 32 chapter-six readings per model from text before alignment.
All matched 859 words with 20 ms median duration error. Three separate
alignments show small changes in the same baseline. Compare within a run.
Comma MAE is across the 58 printed comma boundaries alone. All gap MAE
includes 827 word boundaries. All candidates use seeds 425–428.

| Reader | Comma MAE ms | All gap MAE ms | Mel dB | Pitch cents |
|---|---:|---:|---:|---:|
| Blend A | 86.55 | 15.14 | 5.20 | 96.20 |
| Adjacent Mark | 80.34 | 14.74 | 5.22 | 96.20 |
| Adjacent Mark on all marks | 79.83 | 14.63 | 5.22 | 96.20 |
| Adjacent Wide | 76.21 | 14.44 | 5.22 | 94.89 |
| Blend B | 86.21 | 15.05 | 5.18 | 96.20 |
| Half Blend and half adjacent Mark duration | 81.90 | 14.73 | 5.19 | 96.20 |
| Blend C | 86.38 | 15.11 | 5.20 | 96.20 |
| Sentence Wide | 76.21 | 14.39 | 5.21 | 94.89 |
| Sentence Mark | 82.76 | 14.85 | 5.20 | 95.67 |

For Sentence Mark the aligned median comma error fell from 75 to 60 ms,
P90 rose from 180 to 183 ms and added comma gaps fell from three to one.
Word pitch correlation rose from .7715 to .7766. The paired interval for
all gap MAE change was [−1.20, +.76] ms. Mean changes of passage medians
were +.017 dB [−.020, +.052] and +.123 cents [−1.104, +1.401]. These
intervals include zero. Across all marks the four periods of chapter
six worsened from 145 to 225 ms in run A.

## Listening

Randomized active-level matched pairs, one listener. Counts are preferences
for the new model out of all trials including ties. The second and third
sets were written after the preceding listening rounds.

| Text set | Candidate against Blend | Preferred | Random seed |
|---|---|---:|---:|
| modern-punctuation | Adjacent Mark | 6/14 | 18217933814983300279 |
| same | Adjacent Wide | 7/14 | 12537022918519391715 |
| same | Half mix | 6/14 | 12171820961868346142 |
| modern-punctuation-check | Adjacent Wide | 3/12 | 6217666865313265484 |
| same | Sentence Wide | 6/12 | 9360329910870237699 |
| same | Sentence Mark | 7/12 | 4951430953977064822 |
| modern-punctuation-fresh | Sentence Wide | 5/12 | 18281679200106947013 |
| same | Sentence Mark | 7/12 | 14955421748361791385 |

Using adjacent Mark on all punctuation won 3/6 against comma-only
(seed 9445210551030273823). The pause before “Oh” in code felt too
long. Sentence Mark often separates lists more clearly, including
“a lamp, a rug”. It still rushes “luckily for us”. The voice can sound
thin and the question about locked doors lacks expression. No obvious
clicks or loops. I selected Sentence Mark for the small preference on
both sets and the less pronounced mel regression. Wide had better
chapter timing. A naturalness advantage remains unproven.

In original-first triples I heard a rushed transition into “and, though”
in 0036, misplaced emphasis on “grace” in 0037 and too little space
after “nurses” in 0102 with both readers (Sentence Mark seed
18284012543703036131). Sentence Wide clipped the break after “kite”
in 0091 and joined Orlando too closely to Robin Hood in 0046 (seed
13828260463323359794). Cori's pitch movement remains more distinct.

## Queue and cue

I heard “coo” for “queue”. Phone normalization collapses the palatal
stop of cue and the plain stop of coo. An exploratory expansion of the
dictionary's palatal stops before /ʉː/ affected 127 entries, including
suspicious names. In modern-palatal pairs I preferred the explicit /j/
in queue, cue, cute and queues, preferred the original cubic, and had
no clear preference on the other five (seed 10162377691204780017).
Limit the repair to those four plus cues, queuing and cutie. CPU playback
now sounds like “queue”. The final 32 chapter WAVs matched Sentence Mark
except for one sample differing by one PCM unit in 0020. No affected
word occurs in those scripts.

The CLI streamed 12 fresh texts in 8.59 seconds for 54.31 seconds of
audio. Cold first output took 4.33 seconds, warm median first block
102 ms, real-time factor .072 and peak block difference 7.68 PCM units.

## Reproduce

Start after [Blend](neural-breaths.md) with a fresh output directory
for each command. The original adjacent runs reused cached BERT inputs.

```bash
w=local/cori-speech
python -m training.fit.punctuation_trials "$w/punct"
python -m training.fit.punctuation_trials "$w/punctB" --modes mark wide --seeds 425 426 427 428
python -m training.fit.punctuation_trials "$w/punctS" --sentence --modes mark wide --seeds 425 426 427 428
python -m training.fit.punctuation_trials "$w/punctT" --sentence --modes mark wide --seeds 429 430 431 432
for n in breathsB/diction punctS/mark punctS/wide; do
  python -m experiments.evaluation.modern_readings local/punct-fresh/${n##*/} attention --models "$w/$n" \
    --prompts experiments/protocols/modern-punctuation-fresh.json
done
python -m experiments.evaluation.listening_pairs local/punct-fresh/{diction,mark}/attention \
  local/prom-blind-freshmark --seed 14955421748361791385
python -m experiments.evaluation.reading_trials "$w/breathsB/diction/attention.pt" "$w/test-breathsix"
for n in mark wide; do
  python -m experiments.evaluation.reading_trials "$w/punctS/$n/attention.pt" "$w/test-sent$n"
done
python -m experiments.evaluation.reading_alignment "$w/punct-sentence" "$MFA_ROOT_DIR/pretrained_models" \
  "$w"/test-{breathsix,sentwide,sentmark}
python -m experiments.neural.printed_scores "$w/punct-sentence"
python -m experiments.evaluation.paired_readings "$w/punct-sentence" test-breathsix
python -m experiments.neural.colour_playback local/sent-mark-book "$w"/test-{breathsix,sentmark} \
  --seed 18284012543703036131
cp "$w/punctS/selected/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/punct-stream --prompts experiments/protocols/modern-punctuation-fresh.json
```
