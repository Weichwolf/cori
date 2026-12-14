# VITS timing from audited word and gap durations

The [VITS text-prior fit](neural-vits-text-prior.md) improved pitch at a
fixed duration prediction. Its word-duration errors were 50 ms on
Scarlet Letter and 40 ms on Seacole. Test a duration predictor that
learns from audited word and gap boundaries in addition to the phone
alignment used by VITS.

## Supervision

Start from the predicted-waveform seed 921 reader. Keep its text
encoder, acoustic prior, flow and waveform decoder fixed. Reuse the
[chapter-separated fitting and inner splits](neural-vits-text-prior.md#training-and-timing-controls)
and the frozen VITS monotonic phone alignments. Parse the cached
British eSpeak tokens into lexical spans with punctuation and spaces
outside the word spans. Verify the printed words and clip times
against the audited clause inventory. Reject mismatched word counts.
For each indexed word, compare its connected phoneme string with the
isolated pronunciation after removing stress and length marks. Retain
utterances with at least 75 percent locally compatible words. Assign
direct loss only to supported words, and to gaps between two supported
adjacent words. Retain every token for the inherited phone loss.

Measure each word by the first and last tracked speech frames within
its original aligned span. The interim reference windows have a 10 ms
resolution. Convert to fractional VITS frames on the native 256-sample
clock. In the group training loss, clamp each target to at least the
number of tokens in the span. Piper's ceiling produces at least one
frame per valid token. Use the original group durations when scoring.

| Split | Retained examples | Chapters | Supported words | Excluded by word count | Excluded by pronunciation support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitting | 600 | 106 | 7,366 | 357 | 3 |
| Inner validation | 32 | 12 | 372 | 16 | 0 |

Use three alternatives to the original stochastic predictor at zero
duration noise.

- A uniform baseline keeps the predictor and fits a single scale by
  minimizing mean absolute log utterance-duration error over the fitting
  clips. The scale sweep is .85–1.90 at .01 intervals and applies Piper's
  actual frame ceiling. The selected scale is 1.51.
- The token arm trains Piper's existing two-layer deterministic duration
  predictor with Smooth L1 on log frame counts. Subtract half a frame
  before taking the target log to centre the ceiling.
- The word-and-gap arm uses the same token loss plus .65 times the
  lexical group loss, .25 times the interior gap loss, and .25 times the
  utterance-length loss. The group loss compares log durations, using
  continuous counts centred on the integer ceiling during backpropagation.

Fit with AdamW at .00035, batches of 24 and 640 updates. Match sampled
batches for seeds 931 and 932. Select from steps 100, 320 and 640 on
inner word MAE plus .2 times interior gap MAE. The expanded stochastic
baseline and the uniform alternative use the same parent weights.

| Arm | Selected updates 931 / 932 | Word error, ms MAE | Gap error, ms MAE | Word time ratio | Utterance time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | — | 113.11 | 57.56 | .615 | .711 |
| Uniform | — | 64.66 | 75.18 | .836 | .968 |
| Tokens | 100 / 640 | 120.68 / 118.28 | 58.39 / 58.60 | .593 / .598 | .680 / .692 |
| Words and gaps | 640 / 640 | 58.25 / 55.71 | 45.21 / 46.74 | .843 / .876 | .987 / 1.009 |

These scores use the cached text token groups. The separate held
measurement aligns generated speech directly. Cache preparation and
uniform calibration take 5.2 s. The four RTX 3060 fits take 5.4–7.7 s
each with 441 MiB peak allocated. Verify that all tensors outside the
duration predictor match the parent in each fitted export.

## Reserved audiobook evaluation

Predeclare nine [Scarlet Letter paragraphs](../protocols/scarlet-letter-vits-word-timing.json)
from archive sections 11, 15 and 22. Take three previously unselected
paragraphs per section of 55–135 words using the SHA-256 ordering
`vits-word-timing-v1:{section}:{index}`. Replicate on the eight
[Seacole paragraphs](../protocols/seacole-vits-text-prior.json) and carry
forward the verified frozen parent on that panel. Include Cori + Vocos
on the new Scarlet Letter panel. Verify the frozen predictions for both
panels before scoring either reference. Use the same UK word aligner
and compare common words and voiced points across readers. Each Piper
render uses zero noise and .4 seconds of sentence silence.

Score six Scarlet Letter passages and all eight Seacole passages.
The locator rejected `611-040` and `622-005` for low anchor coverage.
The word tier of `622-009` had 64 entries for the 63 expected alignment
labels, so exclude it before comparing any models. The common evaluation
contains 496 Scarlet Letter words and 1,550 Seacole words, with 2,322
and 7,878 shared voiced points.

| Panel and reader | Word time ratio | Duration median / P90, ms | Mel median, dB | Common F0 median, cents |
| --- | ---: | ---: | ---: | ---: |
| Scarlet Letter, Cori + Vocos | .988 | 30 / 80 | 5.286 | 104.96 |
| Scarlet Letter, VITS parent | .820 | 40 / 140 | 5.958 | 119.44 |
| Scarlet Letter, uniform | 1.103 | 40 / 150 | 6.061 | 123.71 |
| Scarlet Letter, tokens 931 / 932 | .781 / .800 | 50 / 170, 50 / 150 | 6.221 / 6.084 | 124.60 / 126.73 |
| Scarlet Letter, words and gaps 931 / 932 | .995 / 1.029 | 30 / 110, 40 / 120 | 6.220 / 6.235 | 123.71 / 125.20 |
| Seacole, VITS parent | .811 | 40 / 130 | 5.607 | 102.47 |
| Seacole, uniform | 1.082 | 40 / 140 | 5.649 | 101.27 |
| Seacole, tokens 931 / 932 | .761 / .776 | 50 / 160, 40 / 150 | 5.873 / 5.789 | 104.96 / 104.96 |
| Seacole, words and gaps 931 / 932 | .980 / 1.010 | 30 / 100, 30 / 110 | 5.936 / 5.954 | 103.39 / 102.47 |

Average the two word-and-gap seeds within each passage. Relative to
the original VITS reader, equal-passage mean word-duration error falls
by 12.31 ms [−17.20, −7.54] and 13.39 ms [−17.15, −9.41].
Relative to the uniform scale, the reductions are 14.08 ms
[−17.95, −10.30] and 11.73 ms [−14.41, −9.09]. Absolute adjacent-word
gap error falls by 6.42 ms [−13.10, −1.10] and 6.59 ms
[−11.54, −.98] against the original VITS reader. The gap effect
relative to the uniform scale is uncertain on both panels.

The learned timing increases equal-passage mean Mel error by .346 dB
[+.237, +.464] and .415 dB [+.338, +.494] against the parent. The
increases against the uniform baseline are .186 dB [+.090, +.319]
and .280 dB [+.213, +.342]. Intervals are descriptive paired passage
bootstraps with 10,000 draws at seed 931932. The word-and-gap model
misses fewer reference gaps of at least 120 ms, using a synthesized gap
shorter than 70 ms as the miss criterion. It adds more gaps of at
least 80 ms where the reference gap is at most 25 ms. The timing
benefit is measurable with the frozen text prior and decoder. Spectral
distance remains the main trade-off of this version.

## Playback and listening

Seed 932 produces 10.594 seconds of audio in 1.114 seconds on CPU
including model load. It emits the first PCM after .727 s while
stdin is open. Fragmented and complete input agree for all
484,816 PCM bytes.

For two new prompts, fit a separate uniform scale to the output
length of the learned reader on that text. The scales are 1.9984 and
1.5262. Both pairs have exactly matching sample counts and active
level matching. This comparison uses only synthesized waveforms.
The pairs are in the blind listening queue. Retain the level-matched
held comparisons for the largest and smallest timing gains against
uniform pacing on each book. The direct audio interface omitted the
samples offered for listening. Perceived pace and timbre remain
open.

## Reproduction

Use the [Piper pilot environment](neural-vits-pilot.md#environment-and-fitting),
the [waveform coverage inventory](neural-vits-waveform-coverage.md#reproduction),
and the [text-prior checkpoints and frozen alignments](neural-vits-text-prior.md#reproduction).

```bash
. local/env.sh
r=local/vits-word-timing
p=local/vits-text-prior
w=local/vits-waveform-coverage
base="$w/window-32768/metrics/version_1/checkpoints/coverage-02.ckpt"
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"

python -m experiments.neural.vits_word_timing \
    "$p/fit/text-wave-921.ckpt" "$p/prepared.pt" local/cori-speech \
    "$w/data" "$w/cache" "$w/onnx/vits-epoch-3.onnx.json" "$r/fit" \
    --alignment-parent "$base"

mkdir -p "$r/onnx"
for checkpoint in "$r"/fit/*.ckpt; do
    name=$(basename "$checkpoint" .ckpt)
    output="$r/onnx/$name.onnx"
    python -m piper_tts.train.export_onnx --checkpoint "$checkpoint" --output-file "$output"
    cp "$p/onnx/text-wave-921.onnx.json" "$output.json"
done
```

Use the parent's ONNX model with `length_scale=1.51` for the uniform
comparison. Pass the same zero-noise and sentence silence settings
for all Piper recordings. Use `vits_panel.freeze` to freeze the new
Scarlet Letter passages with the Cori + Vocos comparator and
`vits_panel.extend_frozen` to retain the parent on Seacole. Freeze
all variants of both panels before locating the new reference using
`willows_score.references`. Reuse `$p/seacole-reference` for the
Seacole replication. Run `vits_panel.alignment_input` and then
`realign_book.realign` with the same UK dictionary. Score common word
indices and common voiced points, and bootstrap equal-weight paired
passage means with seed 931932.
