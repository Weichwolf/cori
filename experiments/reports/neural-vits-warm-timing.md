# Warm adaptation of VITS word and gap timing

In the [earlier timing screen](neural-vits-word-timing.md), replacing
the duration predictor improved held word timing and increased Mel
error. The listener preferred learned timing to the matched uniform
pace in two of two new-text pairs. In the
[inventory replication](neural-vits-inventory-replication.md), the larger
seed-1042 reader improved pitch and still read 15–18% less matched-word
time than the originals. It won two of three blind new-text comparisons
with Cori + Vocos. The listener reported liking a slower pace and
hearing fewer errors or less distortion in faster variants.

## Fitting

Keep the seed-1042 full-inventory reader and train through the
zero-noise inverse of its stochastic duration predictor. Update its
text projection and conditioning convolutions, 189,888 parameters
across 28 tensors. All other weights match the parent byte for byte.
Use the six-book chapter split from the inventory screen. Match the
eSpeak spans to the audited alignments and exclude unsupported words.
The filter retains 6,251 of 9,646 fitting utterances and 63 of 96
internal validation utterances. A difference in word counts accounts
for 3,389 fitting exclusions and all 33 validation exclusions. Six
fitting examples fail the pronunciation support threshold. The retained
subset is therefore narrower than the waveform fitting inventory.

On fitting alone, search the length scale grid from .85 to 1.90 in .01
increments and minimize absolute log duration ratios using the Piper
frame ceiling. The best constant scales are 1.81 for supported
word-group totals and 1.46 for complete utterances. Fit both arms at
1.81. Minimize log group duration errors for supported words and gaps,
plus utterance duration error and a penalty for drifting from the
parent log durations. The second arm adds a penalty for changes in
within-word log duration shares. This allows a word to gain or lose time
while retaining the relative timing of its tokens. Keep all other
fitting settings matched across arms at each seed.

Each arm uses AdamW at .00007 for 700 batches of 24. Select from steps
100, 320 and 700 by internal validation word MAE plus .20 times gap MAE.
All four fits select step 700. Each takes 28–30 seconds on the RTX 3060.
Timing errors in this table are measured
from token groups before decoding and differ from timings obtained by
aligning the final audio.

| Validation reader | Word MAE (ms) | Interior gap MAE (ms) | Word time ratio | Utterance time ratio |
| --- | ---: | ---: | ---: | ---: |
| Parent, 1.00 | 112.65 | 64.18 | .627 | .732 |
| Uniform, 1.46 | 70.16 | 76.58 | .827 | .969 |
| Uniform, 1.81 | 68.86 | 92.28 | 1.008 | 1.184 |
| Word and gap fit, 1051 | 43.55 | 50.99 | .960 | .993 |
| Word and gap fit, 1052 | 43.16 | 51.10 | .966 | 1.005 |
| Phone-share constraint, 1051 | 44.39 | 55.37 | .974 | 1.013 |
| Phone-share constraint, 1052 | 43.87 | 55.26 | .974 | 1.018 |

## Held narration

Freeze the seven VITS readings and Cori + Vocos on nine
[unused Secret Agent excerpts](../protocols/secret-agent-vits-warm-timing.json)
and the eight [Seacole excerpts](../protocols/seacole-vits-text-prior.json).
Select the new Secret Agent passages by the lowest three SHA-256 ranks
of `vits-warm-timing-v1:{section}:{index}` in sections 11, 13 and 14,
using 55–135 words and excluding repeated text from earlier panels.
Verify both text-only manifests before using either reference. Use zero
noise and .4 seconds of sentence silence for each VITS render.

All 17 passages align, with 2,359 words common to all readers. The
fit's internal word duration gain transfers against the 1.81 control,
which overshoots original aligned word time by 28–29%. The 1.46 control
is the closer held comparison. Against that control, the warm fit
reduces equal-passage mean duration error by 1.92 ms in Secret Agent
and 2.98 ms in Seacole. It increases equal-passage mean Mel error by
.476 and .687 dB. The phone-share constraint recovers .250 and .259 dB
relative to the unconstrained warm fit, with a mean duration cost of
4.03 and 4.78 ms. Across both panel contrasts, Mel effects have the
same direction at both seeds. Cori + Vocos reaches 20 ms median word
error on both panels and has the lowest median Mel and F0 errors.

| Reader | Secret Agent word time ratio | Seacole word time ratio | Secret Agent median Mel (dB) | Seacole median Mel (dB) |
| --- | ---: | ---: | ---: | ---: |
| Cori + Vocos | .988 | .998 | 5.12 | 5.03 |
| VITS parent | .807 | .820 | 5.75 | 5.58 |
| Uniform, 1.46 | 1.054 | 1.064 | 5.85 | 5.72 |
| Uniform, 1.81 | 1.278 | 1.292 | 5.80 | 5.77 |
| Word and gap fit, 1051 / 1052 | 1.080 / 1.086 | 1.108 / 1.112 | 6.28 / 6.28 | 6.38 / 6.39 |
| Phone shares, 1051 / 1052 | 1.114 / 1.117 | 1.138 / 1.138 | 5.99 / 6.07 | 6.12 / 6.12 |

## New-text listening

Queue two blind contrasts on four new prompts. Compare the seed-1052
word and gap fit against a duration-matched uniform render, then the
constraint against a duration-matched word and gap fit. Match each
control by varying inference length scale. Three pairs have identical
PCM length. The fourth differs by one 256-sample frame, about 12 ms.
The listening importer matches active speech level. Direct audio input
is unavailable in the session.

The listener preferred the matched uniform render in both comparisons
with the unconstrained word and gap fit, and the phone-share constraint
in both comparisons with the unconstrained fit. The two small sets use
different prompts. A direct comparison of the uniform and constrained
readers would test which change the listener prefers at matched pace.

As an auxiliary text check, small.en reports one deletion for the
uniform reader and one substitution for the warm word and gap reader
on the first two prompts. On the second two prompts it reports one
substitution for the warm word and gap reader and none for the
phone-share constraint after normalizing `6` to `six`. These are
unverified recognizer differences on four prompts.

The seed-1052 word and gap reader renders 13.05 seconds in 2.70 seconds
in the standalone CPU check. The Piper CLI delivers its first PCM after
1.96 seconds with stdin still open. Split and whole inputs give 593,080
matching PCM bytes. All 371 unit tests and the 48 frozen source cuts pass.
The shared target preparation reproduces all 632 rows of the previous
screen, including tensor values, fold order and rejection counters.

## Sentence level

Piper divides each sentence waveform by its own peak by default. On
seven modern texts synthesized by the parent and warm word and gap
readers, estimate active speech level on 20 ms frames within 30 dB of
the strongest frame in each sentence. Across 18 sentence boundaries,
the median absolute jump is .74 dB with peak normalization and 1.11 dB
at the raw decoder levels. Individual jumps can increase. In the
parent's ferry passage, a raw +1.05 dB transition becomes −3.24 dB.

Test a small correction after peak normalization. Find the median
sentence level in each passage and move levels outside its ±1 dB band
towards the band, with each correction capped at 1.5 dB. Apply a common
gain for PCM headroom and use the existing active-level matcher for the
A/B comparison. Sentence audio and pauses keep the same sample counts.
Screen four modern passages with the parent and constrained readers,
and queue the strongest corrected pair from each. Both selected the
ferry passage. The largest jump drops from 3.24 to 1.74 dB in the parent
and from 2.52 to 1.02 dB in the constrained reader. These two targeted
pairs measure preference on cases where the correction changes the level.

Cori + Vocos also varies across sentences. Its streaming PCM path uses
a common scale, with learned level control in the acoustic path. On
the same seven prompts, its largest measured jump is 7.15 dB. The same
capped correction reduces the selected two Cori jumps from 7.15 to
4.15 dB and from 4.69 to 2.00 dB. Queue those as two additional
blind pairs using identical PCM durations and pauses.

## Reproduction

Use the [Piper environment](neural-vits-pilot.md#environment-and-fitting)
and the [full seed-1042 checkpoint](neural-vits-inventory-replication.md#reproduction).

```sh
. local/env.sh
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"
d=local/vits-full-inventory
p=local/vits-inventory-replication
r=local/vits-warm-timing
parent="$p/full/checkpoints/step-0960.ckpt"
voice="$p/onnx/full-1042.onnx.json"
mkdir -p "$r/onnx"
python -m experiments.neural.vits_warm_timing prepare "$parent" local/cori-speech \
    "$d/data" "$d/cache" "$d/split.json" "$voice" "$r/prepared.pt"
python -m experiments.neural.vits_warm_timing fit "$parent" "$r/prepared.pt" "$r/fit"
for check in "$r"/fit/*.ckpt; do
    model="$r/onnx/$(basename "$check" .ckpt).onnx"
    python -m piper_tts.train.export_onnx --checkpoint "$check" --output-file "$model"
    cp "$voice" "$model.json"
done
```

Use `vits_panel.freeze` with the .35 seed-853 Cori + Vocos baseline and
the parent ONNX at scales 1.00, 1.81 and 1.46. Render each warm checkpoint
at the fitted scale of 1.81 by passing `lengths` to `freeze` or setting
`inference.length_scale` in a copy of its ONNX config before
`vits_panel.extend_frozen`. Use the existing aligned Seacole excerpts.
For the new Secret Agent references, reuse the cached section-level
locators from the full-inventory study and cut and align the new excerpts
with `willows_score.references`. Align the verified renders with
`vits_panel.alignment_input` and `realign_book.realign` on the same UK
dictionary. Use `vits_matched` for common aligned words and shared
voiced measurements, and pass each seed-specific pair for the desired
contrast.
