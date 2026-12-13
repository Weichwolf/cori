# Pauses at changes of voice

The [phrase timing study](neural-phrase-pace.md) found large misses after
questions and exclamations. We tested a sentence pause predictor using the
words on both sides, dialogue state and layout. The model changes printed
sentence gaps only. Existing models still control speech and breaths.

## Data and fitting

Use uninterrupted sequences of complete punctuation-bounded clauses in
inventory chapters of the four books. Restore source quotation spans,
move question and exclamation marks inside the closing quotes and retain
paragraph breaks. Measure the interval between the last aligned speech
frame on the left and the first on the right. These gaps can include
breaths. Among 2,197 training passages there were 2,857 sentence seams.
For questions the median was 400 ms before reporting phrases (59 cases),
940 ms in unquoted narration (23) and 1,390 ms across paragraphs (60).
Paragraphs take precedence in this breakdown, followed by reporting
phrases. The samples are small.

Reserve clips with first SHA-256 byte below 51 for step selection (590
seams), fitting on 2,267. Train four seeds 621–624 per model. Use 32
hidden SiLU units, dropout 0.2, AdamW, batches of 256, smooth L1 in
seconds with beta 0.10 and gradient norm limit one. Average validation
MAE across seeds, refit at the chosen step on all training seams, then
average the four predictions and clamp to 120–2,200 ms. A separate run
reproduced the training records and all twelve weight sets exactly.

| Model | Inner MAE in ms at 10 / 25 / 50 / 100 / 200 / 400 / 800 steps | Selected | GPU seconds | MiB |
|---|---|---:|---:|---:|
| Layout | 650 / 316 / 272 / 262 / 261 / 257 / 256 | 800 | 8.33 | 65 |
| Context | 632 / 389 / 257 / 226 / 223 / 221 / 219 | 800 | 8.23 | 65 |
| Semantic | 377 / 274 / 257 / 248 / 238 / 245 / 255 | 200 | 5.18 | 405 |

Layout uses the mark and paragraph indicator. Context adds quotation
changes, attribution cues in both word orders, neighbouring lengths,
punctuation and lexical indicators. Semantic also sees three frozen BERT
vectors around the sentence boundary. Use learning rates .004 for Layout
and Context and .001 for Semantic. RTX 3060 timings include selection
and refits, excluding feature preparation. Peak allocated memory includes
the frozen encoder for Semantic.

## Playback

Freeze all text-driven controls, gains and audio in each comparison before
opening development references. The panel covers 99 sentence seams in
70 passages on tracks 5, 110, 211 and 326. Aligned gap MAE uses the phone
clock. Quiet MAE measures the longest contiguous run of 20 ms windows at
least 30 dB below peak window power within 450 ms of each gap. This checks
the actual audio and is sensitive to breaths and background noise.
A false long gap means predicting at least 900 ms for under 500 ms, a
missed long gap the converse.

| Reader | Gap mean / median absolute error, ms | Quiet MAE, ms | Errors over 250 ms | False / missed long |
|---|---:|---:|---:|---:|
| Inverted | 250 / 169 | 254 | 36 | 2 / 2 |
| Layout | 285 / 240 | 290 | 47 | 3 / 1 |
| Context | 208 / 139 | 212 | 30 | 3 / 0 |
| Semantic | 248 / 198 | 240 | 35 | 1 / 0 |
| Selective | 229 / 151 | 232 | 34 | 2 / 0 |
| Inverted stream | 268 / 212 | 273 | 40 | 1 / 5 |
| Context stream | 218 / 150 | 219 | 34 | 3 / 0 |
| Selective stream | 236 / 168 | 240 | 37 | 1 / 1 |

Context improved the mean gap error by 41 ms offline (95% paired passage
bootstrap interval for the change −77 to −5 ms) and 50 ms streamed
(−100 to −5 ms). Quiet error moved in the same direction at 25 and 35 dB.
Offline mean errors for full stops, questions and exclamations changed
from 241 / 350 / 241 to 221 / 171 / 136 ms respectively. Only eight
questions and ten exclamations were present. These are repeated development
comparisons with no adjustment for model selection.

Streaming keeps the existing input release policy and remembers the prior
chunk's starting quote state. At the next chunk the leading gap makes up
any missing time after accounting for the emitted tail. It cannot retract
audio or shorten a minimum lead, including an existing paragraph lead.
The follow-up Selective variant applies Context only to questions and
exclamations within paragraphs without a recognised reporting phrase.
It changed ten gaps offline and nine streamed. All results are on the
same panel, including the post hoc Selective comparison.

## Listening

I listened to two blinded, active-level matched comparisons using new
prompts checked against the four books. Context preferences in a–l order
were `22111222-222`. Pair g had identical PCM. Counting it as a tie
gives five wins, five losses and two ties. The longer beat before “The
station clock had stopped” helped the change of voice, but some short
dialogue exchanges dragged. On the separate question and exclamation
set my preferences were `112112211-12` for Selective, seven wins, four
losses and one tie. The pause after “Is that your phone?” worked well.
“Stop!” felt detached from the next sentence. I heard no clear clicks
or loops. These are exploratory judgements from a single listener.

I compared level-matched originals with Inverted and Context directly.

- 211-0018-8 gained most. The pause after “fiery chaos” grew from 406
  to 882 ms, leaving a more convincing beat. Cori takes 1,380 ms and
  returns in a softer register. Both synthetic voices stay rather bright.
- 211-0031-8 improved from 418 to 836 ms after “What hasn't?” against
  1,570 ms. The new breath sounds less abrupt, but the transition from
  character to narrator still lacks Cori's change of tone.
- 110-0003-7 regressed most. After “best man” the original takes 500 ms.
  The gap lengthened from 731 to 1,184 ms, slowing the joke, and the
  next sentence break also feels too long.
- 211-0028-5 had the largest residual. After “God knows” the alignment
  gives zero ms, but there is an audible breath in the recording. Both
  predictions exceed a second. The reference whisper is also missing.
  This is a reason to measure audible quiet alongside phone gaps.

Standalone CPU WAV and piped-input streaming both produced intelligible
audio for the station prompt. The stream has a different breath and tail
from full-text playback. These checks do not establish real-time CPU speed.

## Transfer and blending

Leave each book out of the new Context fit in turn. Use 800 steps with
the same four seeds and measure aligned errors on that book's training
inventory. The parent has seen the inventory, and step selection used a
mixed-book inner split. This is a transfer diagnostic for the new pause
head within the existing neural reader.

| Inventory group | Seams | Inverted | Context | Half blend estimate |
|---|---:|---:|---:|---:|
| Frankenstein | 833 | 246 | 259 | 233 |
| A Guide to Men | 59 | 331 | 413 | 364 |
| The War of the Worlds | 1,053 | 243 | 222 | 222 |
| Black Beauty | 912 | 258 | 243 | 237 |
| All | 2,857 | 250 | 244 | 233 |
| Full stops | 2,220 | 267 | 252 | 245 |
| Questions | 243 | 211 | 229 | 211 |
| Exclamations | 394 | 183 | 204 | 178 |

The 411 eligible Selective cases regressed from 212 to 232 ms. The
difference between that result and the small development panel cautions
against changing all question and exclamation gaps. After inspecting the
transfer errors, screen an equal blend of the two rounded clocks. Its
paired interval over 2,179 source clips was −21 to −14 ms. This interval
is exploratory because the same cases informed the blend choice.

A further full playback test combines the parent duration and continuous
Context prediction before rounding. Offline mean gap error fell from
250 to 221 ms, while the median rose from 169 to 177 ms. Streamed mean
error fell from 268 to 229 ms and the median from 212 to 168 ms. Quiet
MAE at 30 dB fell from 254 to 227 ms offline and 273 to 231 ms streamed.
The blend had three false long pauses and zero missed long pauses in
each mode. On a third, separate set of twelve new prompts I preferred
positions `-12112-21112`, giving the blend three wins, seven losses and
two ties. The shorter pause between the two sentences of directions
helped. In the tap and radio example the parent flowed more naturally.
The three listening sets have different texts, so comparisons between
their win rates are uncertain.

Keep Inverted as the default. Retain Context and Blend for comparison.
The measured gain does not resolve expression. After “Who's there?” and
“What hasn't?” the voice should also change. Next measure pitch and
intensity resets between successive speech spans alongside duration and
audible quiet. Test a joint predictor against the pause-only models on
held-out clips, including short replies and unquoted sentences.

## Buffered context in streaming

Reuse the saved Context weights. Dialogue uses them at non-paragraph
sentence seams with quoted speech on either side or with a preceding
question or exclamation. Buffered applies the same predictions. When
the successor is already in the input buffer, it emits at most half of
the predicted gap before the following chunk, which accounts for the
audio already emitted. The tail can be shorter than the original
punctuation-specific minimum. The input release policy and paragraph
handling are shared. If a partial successor is still arriving, the tail
can use the ordinary punctuation rule, so packetization can affect the
result. An open-pipe probe returned PCM with the successor still unsent.

Freeze three sets of streamed controls and WAVs before measuring the
70 development passages used earlier in this study. Exactly 29 of the
99 seams meet the new selection rule. Alignments describe phone gaps
and the quiet measurement describes the waveform.

| Reader | All aligned MAE, ms | Selected aligned MAE, ms | Quiet MAE at 30 dB, ms |
|---|---:|---:|---:|
| Inverted | 268.07 | 252.35 | 273.54 |
| Dialogue | 232.75 | 131.80 | 237.98 |
| Buffered | 231.54 | 127.67 | 237.58 |

Buffered changes five aligned gaps relative to Dialogue and improves
four. The 95% paired passage bootstrap interval on all gaps is −3.07 to
−0.04 ms. In 326-0006-11 the gap changes from 778 to 685 ms, against 680 ms
in the recording. In 326-0004-9 it moves from 778 to 662 ms, against
720 ms. All 33 paragraph gaps keep the same aligned duration. The worst
error is after “God knows” in 211-0028-5. It was assigned 1,138 ms
against zero aligned gap and 160 ms measured quiet in the recording.
The source has two separate quotes at this paragraph break. This
version of the fixture merged them. See the audit in
[paragraph timing](neural-paragraphs.md#paragraph-breaks-in-dialogue).

Eight fresh dialogue prompts render through the same CLI path. Buffered
shortens the stream by up to 511 ms relative to Dialogue on these prompts.
The candidate produced a nonempty WAV through the CPU streaming interface. This evaluation could read PCM and timing data. Audio was
unavailable for direct listening in the tool output, so there are no
listener preferences for this trial. Buffered remains experimental.

```sh
. local/env.sh
p=local/buffered-replay
w=local/cori-speech
python -m training.fit.buffered_trials "$p" local/turns/context
for model in inverted dialogue buffered; do
  python -m experiments.evaluation.modern_readings "$p/new/$model" attention --stream \
    --models "$p/models/$model" --prompts experiments/protocols/modern-buffered.json \
    --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/new/dialogue/attention" "$p/new/buffered/attention" \
  "$p/pairs" --seed 61282304
printf '%s\n' '“Are you still there?” “Yes.” She turned her head.' | \
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 ./cori.py attention --stream \
  --models "$p/models/buffered" -o "$p/cpu.wav"
```

## Rebuild

Follow the [lab setup](../../docs/control-lab.md) through Inverted and use a fresh
local directory. The training cache and all generated material stay local.

```bash
p=local/turns
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.turn_data "$p/train.json"
python -m training.fit.turn_trials "$p"
python -m experiments.neural.turn_transfer "$p"
python -m experiments.neural.turn_playback "$p/valid" "$w/inverted" "$p"/{context,semantic,layout}
python -m experiments.neural.turn_score "$p/valid" inverted layout context semantic
for m in context selective blend; do
  python -m experiments.neural.turn_playback "$p/stream-$m" "$w/inverted" "$p/$m" --stream
  python -m experiments.neural.turn_score "$p/stream-$m" inverted "$m"
  if test "$m" != context; then
    python -m experiments.neural.turn_playback "$p/full-$m" "$w/inverted" "$p/$m"
    python -m experiments.neural.turn_score "$p/full-$m" inverted "$m"
  fi
  case "$m" in
    context) prompts=modern-turns; seed=5338158948336921258 ;;
    selective) prompts=modern-turn-selective; seed=4126867446045917152 ;;
    blend) prompts=modern-turn-blend; seed=11065450242003966592 ;;
  esac
  for model in "$w/inverted" "$p/$m"; do
    python -m experiments.evaluation.modern_readings "$p/new-$m/${model##*/}" attention --models "$model" --prompts "experiments/protocols/$prompts.json" --corpus "$w/dash-joins/four-books/clips.json"
  done
  python -m experiments.evaluation.listening_pairs "$p/new-$m/inverted/attention" "$p/new-$m/$m/attention" "$p/ab-$m" --seed "$seed"
done
CUDA_VISIBLE_DEVICES='' ./cori.py attention '“Are we too late?” The station clock had stopped.' --models "$p/context" -o "$p/cpu.wav"
printf '%s\n' '“Are we too late?” The station clock had stopped.' | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/context" -o "$p/stream.wav"
```
