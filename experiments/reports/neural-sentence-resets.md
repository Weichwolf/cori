# Pitch, intensity and timing after a sentence break

Keep Inverted for both CLI modes. Feedback reduces the streaming pitch
reset error by 45 cents. In a separate blind streaming comparison I
preferred Inverted in seven of twelve pairs. None of these heads earns
a larger training run.

## Learning from the reader

Follow the [sentence gap study](neural-turns.md) for splitting and text
restoration. Freeze Inverted controls, gains and audio from the text of
2,197 intact inventory passages. For each of 2,857 sentence boundaries,
take up to 300 ms of active frames on each side within the adjacent
clauses. Measure the aligned gap, difference in mean log voiced F0
(Praat at 85–420 Hz every 10 ms, nearest sample on each frame clock)
and difference in mean power in dB. Require four voiced frame positions
on each side for each recording. Mask missing pitch on 99 training rows.

Train on recorded minus rendered values. Bound each output with tanh
at 300 ms, 200 cents and 3 dB. Use masked smooth L1 on these normalized
targets with beta 0.4, AdamW at 0.005, gradient norm limit 2, batch 256,
one SiLU layer and dropout 0.2. Average the four heads initialized with
seeds 631–634. They share minibatches and gradient clipping. Choose the
lowest mean MAE ratio to the unmodified reader across three outputs at
10, 25, 50, 100, 200 or 400 updates on 590 inner seams after fitting
on 2,267. Refit on the full training set. Each sweep includes four
additional fits leaving one book out of head training. The parent and
step selection have seen inventory examples from those books.

| Model | Inputs | Width | Inner gap / pitch / level at 400 | Book transfer gap / pitch / level |
|---|---|---:|---:|---:|
| Inverted | Frozen | | 240 / 227 / 3.14 | 250 / 232 / 3.18 |
| Text | 20 text and layout features | 32 | 222 / 202 / 3.05 | 237 / 219 / 3.20 |
| Clock | Text and predicted gap | 32 | 217 / 202 / 3.06 | 235 / 219 / 3.21 |
| Feedback | Clock, predicted pitch, voiced fraction and energy on both sides and their differences | 32 | 219 / 201 / 3.01 | 235 / 216 / 3.22 |
| Wide | Feedback inputs | 128 | 218 / 202 / 3.01 | 235 / 218 / 3.20 |

All chose 400. Feedback inner pitch MAE fell from 227 to 208, 207,
204, 203, 202 and 201 cents. The four sweeps took 9.25–9.65 seconds
each on the RTX 3060 with 66–67 MiB peak allocated for training,
excluding rendering and label extraction. A separate Clock and Feedback
rerun reproduced every fitted head tensor exactly.

Estimated gap MAE in ms on held books uses the previous Context and
frame-rounded Blend predictions. The new heads use continuous residuals
here. This screen assumes perfect transfer of the changes to the audio.

| Book | Count | Inverted | Context | Blend | Text | Clock | Feedback | Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 833 | 246 | 259 | 233 | 247 | 244 | 243 | 241 |
| 1 | 59 | 331 | 413 | 364 | 356 | 372 | 374 | 379 |
| 2 | 1053 | 243 | 222 | 222 | 220 | 216 | 214 | 216 |
| 3 | 912 | 258 | 243 | 237 | 239 | 241 | 242 | 243 |
| Pooled | 2857 | 250 | 243 | 233 | 237 | 235 | 235 | 235 |

## Actual playback

Resize silence phones with a 100 ms floor inside a passage. Across
streamed chunks only extend leading silence, carrying prior text, quote
state, trailing silence and predicted end features. Apply pitch and gain
to the following clause for 300 ms of speech and taper to zero by 600 ms.
Feedback and Wide require an extra acoustic pass. No reference enters
inference. Freeze all controls, gains and WAVs in each panel before
scoring against tracks 5, 110, 211 and 326. These are development data.

MAE over 70 passages and 99 seams, with pitch on 94 common seams.
Quiet measures the longest run 30 dB below peak in 20 ms windows
within 450 ms of the gap. Reset errors measure differences between
edges. They have a different interpretation from frame pitch errors.

| Playback | Model | Gap ms | Quiet ms | Pitch cents | Level dB |
|---|---|---:|---:|---:|---:|
| Full | Inverted | 250 | 254 | 226 | 3.56 |
| Full | Context | 208 | 212 | 223 | 3.54 |
| Full | Blend | 221 | 227 | 228 | 3.55 |
| Full | Text | 232 | 234 | 218 | 3.49 |
| Full | Clock | 220 | 223 | 222 | 3.47 |
| Full | Feedback | 219 | 220 | 224 | 3.46 |
| Full | Wide | 217 | 222 | 218 | 3.46 |
| Stream | Inverted | 268 | 273 | 269 | 4.08 |
| Stream | Context | 218 | 219 | 317 | 4.14 |
| Stream | Blend | 229 | 231 | 297 | 4.11 |
| Stream | Clock | 236 | 240 | 240 | 3.92 |
| Stream | Feedback | 241 | 244 | 224 | 4.00 |

Paired bootstrap over passages (10,000 draws) puts the Feedback change
in pitch MAE at −24 to +22 cents offline and −62 to −27 streamed (95%).
Its signed pitch bias moves from +59 to −29 and +162 to +91 cents
respectively. On 13 returns from quotation to narration, full pitch
error rises from 167 to 209 cents while level improves from 2.93 to
2.50 dB. Streamed pitch improves from 227 to 192 cents. Only six gaps
were below 500 ms with a following clause up to four words. Full Feedback
gap error there falls from 127 to 121 ms and level error rises from
3.56 to 3.99 dB. This subset can include narration.

## Listening

I listened to active-level matched pairs in randomized order and recorded
first, second or tie before reading each key. Single listener, slight
preferences, shared full-text prompts. The streamed set uses fresh text.
All prompt sets passed the corpus overlap check.

| Candidate against Inverted | Choices a–l | Candidate / Inverted / tie |
|---|---|---|
| Full Feedback | 2-2121-112-2 | 5 / 4 / 3 |
| Full Clock | 1-2121-121-1 | 5 / 4 / 3 |
| Stream Feedback | 121-21211-12 | 3 / 7 / 2 |

I liked both full candidates on the lift and tram transitions. The
phone and tablet replies felt smoother in Inverted. The streamed
“Almost” settled well in Feedback, but “Really?” and “We walk” felt
more alive in Inverted. The voice is clear and recognisably British.
Breath noise is often similarly placed across different emotions.
CPU file and streaming playback of the camera question were intelligible,
with a more detached second sentence in the stream. I heard no obvious
clicks or loops in these samples.

I also compared matched original, Inverted and Feedback excerpts.

- 326-0006-11 at word boundary 37 improved from 353 to 124 cents.
  “Nobody” connects more smoothly, though Cori moves through the
  question and answer faster and gives “fall” a more distinct turn.
- 05-0062-7 at 12 regressed from 293 to 694 cents. The original
  “If you do” lifts lightly. Feedback sounds weighted down. At
  05-0040-214 the worst pitch error reached 988 cents. I hear a
  much smaller difference on “For my own part”. Changing Praat's floor
  from 85 to 100 Hz moves the original preceding median from 91 to
  180 Hz. The Feedback reset error drops to 88 cents. This suggests
  octave ambiguity. Across the panel at 100 Hz, Inverted and Feedback
  yield 220 and 204 cents offline and 254 and 211 streamed. The paired
  95% interval still crosses zero offline and excludes it streamed.
  This secondary check used the same frozen audio and no refitting.
- 211-0042-8 both improves the level after “he said” and worsens it
  before “Wiped out”. Cori gives the separate impacts more weight.
- 211-0028-5 still misses the whispered voice and intimate quick exchange.
  “God knows” sounds too projected and the next gap is about a second
  too long. The synthetic voice loses the speaker's changing identity
  in dialogue even when individual vowels sound close.

The next comparison should model several plausible prosodic trajectories
per sentence with a text-conditioned mixture and a matched single-output
control. Check held likelihood, diversity, acoustic transfer and blind
preferences before increasing model size.

## Rebuild

Start with the [previous study](neural-turns.md) through Context, Blend
and transfer.json. Use a fresh directory for the following commands.

```bash
p=local/resets
w=local/cori-speech
mkdir "$p"
for i in 0 1; do
  python -m experiments.neural.reset_data "$p" --shards 2 --index "$i"
done
python -m experiments.neural.reset_targets "$p" --shards 2
python -m experiments.neural.reset_trials "$p"
python -m experiments.neural.reset_transfer "$p" local/turns/transfer.json
models=("$w/inverted" local/turns/{context,blend} "$p"/{feedback,clock})
python -m experiments.neural.turn_playback "$p/valid" "${models[@]}" "$p"/{text,wide}
python -m experiments.neural.turn_playback "$p/stream" "${models[@]}" --stream
for floor in 85 100; do
  python -m experiments.neural.reset_score "$p/valid" inverted context blend feedback clock text wide --floor "$floor"
  python -m experiments.neural.reset_score "$p/stream" inverted context blend feedback clock --floor "$floor"
done
for m in "$w/inverted" "$p"/{feedback,clock}; do
  n=${m##*/}
  args=(attention --models "$m" --corpus "$w/dash-joins/four-books/clips.json")
  python -m experiments.evaluation.modern_readings "$p/new/$n" "${args[@]}" --prompts experiments/protocols/modern-resets.json
  if test "$n" != clock; then
    python -m experiments.evaluation.modern_readings "$p/live/$n" "${args[@]}" --prompts experiments/protocols/modern-resets-stream.json --stream
  fi
done
python -m experiments.evaluation.listening_pairs "$p/new"/{inverted,feedback}/attention "$p/ab-feedback" --seed 16777698364519460675
python -m experiments.evaluation.listening_pairs "$p/new"/{inverted,clock}/attention "$p/ab-clock" --seed 14828911318411747943
python -m experiments.evaluation.listening_pairs "$p/live"/{inverted,feedback}/attention "$p/live-ab-feedback" --seed 18080610451849950078
CUDA_VISIBLE_DEVICES='' ./cori.py attention '“Is the camera on?” The little red light blinked twice.' --models "$p/feedback" -o "$p/cpu.wav"
printf '%s\n' '“Is the camera on?” The little red light blinked twice.' | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/feedback" -o "$p/stream.wav"
```
