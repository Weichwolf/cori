# Text-side decoder experiments on trixie

Use the [direct intermediate](bank-rebuild.md) and the isolated inventory.
Reserve room for compiler parameters by packing a few additional eligible
one-shots. The stress dictionary contributes only the primary vowel index
when the syllable count agrees. Pronunciation remains British. The default
CLI and stream use the same espeak-ng British fallback for missing words.
The optional MFA G2P override remains available for batch experiments.

```sh
src=sounds/speech
work="$PWD/local/cori-speech"
corpus="$work/four-books"
base="$work/room"
bank="$work/dynamics"
python "$src/finish_bank.py" "$corpus" "$work/base" "$work/base-pitch.json" "$base" --reserve 24000
python -m pip download --no-deps cmudict==1.1.3 -d local/pip
unzip -p local/pip/cmudict-1.1.3-py3-none-any.whl cmudict/data/cmudict.dict > "$base/stress.dict"
python "$src/train_decoder.py" "$corpus" "$base" "$bank"
python "$src/check_stream.py" "$bank" "$work/dynamics-stream" --long-first --repeat 15
python "$src/check_stream.py" "$bank" "$work/fresh-stream" --prose
python "$src/search_decoder.py" "$corpus" "$bank" "$work/search.json"
```

Repeat [development evaluation](bank-rebuild.md#development-listening)
with the appropriate bank and fresh output directories. Use the optional
`--search "$work/search.json"` on a fresh decoder build to reproduce the
search candidate. All models and recordings stay under local/.

## What can the renderer express?

Run `python sounds/speech/prosody_probe.py "$corpus" "$work/base-finished" "$work/controlled"`
and realign the controlled folder with realign_book.py as in development.
The 12 inventory readings exclude the bank source intervals with a 100 ms
margin. Providing measured word durations and median vowel pitch to the
planner is a diagnostic confined to these training passages. Across 265
words this reduced pitch error from 158.52 to 85.51 cents and timing error
from 50 to 40 ms. Spectral distance rose from 7.07 to 7.28 dB. Both
versions rushed “How slowly the time passes here” on direct comparison.
Sample selection and shared pitch/time control limit the benefit of even
accurate word-level targets.

## Gradient training and constrained decoding

Five-word windows of stress, phone counts, function words, punctuation,
baseline pitch and timing supply 108 inputs. CUDA AdamW fits two tanh
layers of width 40 and 16, then two residuals. The loss averages separate
masked smooth L1 means with beta 0.6 on log-duration divided by 0.24
and pitch cents divided by 160. Silence has no pitch target. Evaluate
int8 weights on inventory chapters divisible by five after every epoch.
This split measures the additional residual predictor only. The underlying
bank and baseline include all inventory chapters. No development or
locked chapters enter fitting.

Epoch 28 of 32 minimized the mean of relative errors on 23,665 words.
Log-duration MAE fell from 0.19341 to 0.16768 and pitch MAE from 161.73
to 154.89 cents. Refit on all 113,365 words including 89,199 pitch labels.
Independent training runs gave phrase-model SHA-256
`21d2f67186c626594bc0a329f865bcd435fe992b486bb1ce916084d5fe49cca6`.
The complete budget estimate is 29,984,201 bytes.

Predicted targets feed the existing constrained path search over recorded
regions, key and velocity pairs. Vowel gates, onset-protected bends and
DIN delivery remain deterministic. A robust regression predicts pauses
and inventory phone levels drive smoothed CC2 against a dry preview.
The preview is generated exclusively from the bank and provisional MIDI.
No filter gestures were added to this patch.

| Development variant | Mel dB | Pitch cents | Duration ms | p90 ms | Word F0 SD cents | New gaps >35 ms |
|---|---:|---:|---:|---:|---:|---:|
| Rule and table baseline | 7.43 | 134.97 | 40 | 140 | 128 | 5 |
| Residual network | 7.32 | 136.39 | 40 | 130 | 139 | 6 |
| Plus timing and wider register | 7.32 | 134.97 | 40 | 120 | 166 | 6 |
| Plus pause and CC2 models | 7.33 | 133.24 | 40 | 126 | 166 | 4 |
| Plus sampled search | 7.34 | 136.75 | 40 | 120 | 158 | 5 |

All rows use 12 track-six passages and 345 words, with independent
alignment per run. Small differences can reflect alignment noise.
Keep the pause and CC2 variant. Its body-level median error fell from
3.13 to 2.45 dB versus baseline. Pitch spread still trails the original
245 cents. Four new and 14 extended gaps remain. Listening to 06-0034
reveals a shortened “caprice” and an abrupt change in “submit”.
06-0059 still has a rough “natural” and discontinuous “regulated”.

## Cross-entropy search

Seed 927 samples 12 decoder settings per generation over five generations.
Keep the baseline and best so far, then update a diagonal Gaussian from
the best quarter. Discard incomplete one-shots. The objective compares
level-normalized 48-band log-Mel trajectories on 256 normalized time
steps. Average bidirectional nearest-frame costs with a 0.18 penalty per
displaced step. Add half the absolute difference in mean absolute
spectral change and five times the absolute log passage duration ratio.
This proxy admits non-monotone matches and can miss repeated syllables.

The six fitting readings improved from 6.80994 to 6.64007. Six separate
inventory chapters moved from 6.69200 to 6.68920. The candidate failed
to improve development pitch or sound more connected. CPU replay and
CUDA agreed on all 4,988,463 development frames. Keep the search as a
diagnostic and discard these settings.

## Streaming

A 22-word lookahead limit bounds unpunctuated blocks. The mixed 102-block
test repeats modern text following a 19-word opening. Startup was 1,476 ms,
first delivery 187 ms after readiness and minimum lead 263 ms. Delivery
p50/p95/p99 was 59/77/89 ms. All 2,451 notes replayed identically without
starvation. Twenty distinct sentences gave 90/121/125 ms and 324 ms
minimum lead over 628 notes. These are local pipe measurements with
input available immediately. The cold start is separate from the lead.
The new parcel story is understandable but sounds pieced together,
particularly “wet Thursday morning”. No audio quality gate has passed.
