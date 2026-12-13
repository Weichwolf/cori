# Sentence pauses edited after waveform generation

The [contextual pause model](neural-streamed-pauses.md) shortened many
sentence gaps on the held Scarlet Letter panel. Its mel and pitch inputs
used the new clock, so the spoken waveform changed as well. This experiment
uses the original combined reader for all speech and the mixed context
reader for the lengths of its silent spans. Both use Vocos.

## Method

Match each gap by the number of speech frames that precede it. Require
identical phone and word indices across those speech frames. Copy speech
samples and their gain and frame annotations from the parent. Cut the
centre of a shortened gap with up to 10 ms of raised-cosine overlap.
For a lengthened gap, fade into and out of inserted silence at its centre.
Keep the pause edges where possible to retain existing breath and decay.
The WAV is already gain-adjusted. The saved gain envelope is interpolated
inside changed gaps for inspection.

Freeze all three reads from text before aligning the original recording.
The derived read records hashes for its two inputs, its recipe and every
output alongside the independently synthesized reads. This is an offline
test of waveform editing.

The first new panel assigned the complete Gutenberg introduction to
LibriVox track 1. Only two of ten selected paragraphs were actually on
that track and aligned. The introduction spans tracks 1–3. For the
[replacement panel](../protocols/scarlet-letter-waveform-pauses.json),
establish which printed paragraphs each track contains from the first
alignment and the existing transcript timestamps for tracks 2 and 3.
Exclude previously selected paragraphs from earlier studies, the opening
paragraph and the two scored in the first attempt. Select whole paragraphs
by hashed index within each track, with 70–250 words and at least two
sentence boundaries. Freeze the ten new renders before extracting their
reference clips. Their 1,714 words have no exact twelve-word run from a
fitting transcript.

## Newly aligned introduction

All ten paragraphs aligned. On 39 within-paragraph sentence gaps, both
ways of applying the learned timings reduce mean absolute error from
494 to 206 ms. Waveform editing reduces acoustic quiet error from 498
to 212 ms. Equal passage weighting gives a mean gap error change of
−311 ms [−385, −236] in a descriptive bootstrap.

| Metric | Parent | Mixed in the model | Mixed applied to the WAV |
| --- | ---: | ---: | ---: |
| Sentence gap MAE, ms | 494.03 | 206.42 | 206.42 |
| Acoustic quiet MAE, ms | 497.95 | 213.33 | 212.31 |
| Median F0 error, cents | 119.44 | 119.44 | 119.44 |
| Median word mel error, dB | 5.618 | 5.610 | 5.618 |
| Median word duration error, ms | 27.51 | 27.51 | 27.51 |

At the full stop in `603-045`, the pause moves from 778 to 1,428 ms
against 1,480 ms in the recording. The largest remaining error is in
`602-014`. Its 824 ms prediction still falls 556 ms short.

## Previous panels

| Panel and metric | Parent | Mixed in the model | Mixed applied to the WAV |
| --- | ---: | ---: | ---: |
| Scarlet Letter, sentence gap MAE, ms | 433.65 | 176.66 | 176.66 |
| Scarlet Letter, acoustic quiet MAE, ms | 439.17 | 181.67 | 179.44 |
| Scarlet Letter, median F0 error, cents | 97.84 | 102.47 | 97.84 |
| Scarlet Letter, median word mel error, dB | 5.418 | 5.419 | 5.418 |
| Secret Agent, sentence gap MAE, ms | 258.48 | 188.94 | 188.94 |
| Secret Agent, acoustic quiet MAE, ms | 263.53 | 200.59 | 190.59 |
| Secret Agent, median F0 error, cents | 119.44 | 122.26 | 119.44 |
| Secret Agent, median word mel error, dB | 5.579 | 5.616 | 5.579 |

The gap metric uses 72 within-paragraph sentence boundaries from 12 Scarlet
Letter passages and 34 from six scored Secret Agent passages. Quiet time
uses the longest run of 20 ms windows at least 30 dB below the strongest
window of the passage, searching within 450 ms on either side of the gap.
Equal passage weighting gives a timing
change of −261 ms [−311, −216] on Scarlet Letter and 0 ms [−97, +152] on
Secret Agent from descriptive passage bootstraps. Secret Agent still has an
error of 689 ms at the question in `515-038`.

The copied speech PCM matches bit for bit after removing the silent spans.
Word duration, pitch, mel and relative level agree with the parent to the
reported precision on both panels. Windowed harmonicity can also include
adjacent gaps. Median strong-word harmonicity error on Scarlet Letter is
3.73 dB for the parent and 3.82 dB after waveform editing. On Secret Agent
it is 3.70 and 3.69 dB.

## Playback and limits

The original reference, parent, mixed render and edited render are
available for the clearest timing improvement and the largest remaining
error on each panel. Two newly written English passages, including a
question and an explicit paragraph break, also rendered on CPU without
CUDA. Their paired WAVs are level matched with shuffled order.

The parent speech and edited speech contain identical samples across all
three panels and the two modern prompts. The controlling label is
silence. It can contain breath, decay or other low-level sound, which a
cut can still change. Direct listening audio was unavailable to the
reviewer. Keep this as a candidate for an audition before introducing it
into streaming playback. The spectral and F0 errors on the new panel
remain above the development targets.

## Running the comparison

Use the checkpoints from the [streamed pause study](neural-streamed-pauses.md)
and the pinned Whisper setup from the [inventory scale study](neural-inventory-scale.md).

```bash
. local/env.sh
r=local/waveform-pauses
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-waveform-pauses.json
mkdir -p "$r"
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/preface-frozen" \
    --edition scarlet-letter --protocol "$p" \
    --model parent local/combined-readers/models/combined-573.pt \
    --model mixed local/streamed-pauses/fit/mixed/neural.pt \
    --retime edited parent mixed
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 1 2 3
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/preface-frozen" "$r/preface-scored" \
    --edition scarlet-letter --protocol "$p" --accents --harmonics --gaps \
    --whisper-model "$asr/small-en"
```

For the previous panels, use the earlier protocols and the same two
checkpoints and pass the existing reference folder as `--aligned-reference`
instead of resolving the references again.
