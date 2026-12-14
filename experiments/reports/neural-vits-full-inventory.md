# Broader VITS inventory at fixed waveform exposure

The [previous end-to-end continuation](neural-vits-waveform-coverage.md)
used 3.630 hours of Cori's speech and improved the aligned prior more
than posterior reconstruction. Its free duration predictions still ran
short. This experiment compares two inventory sizes at equal generator
and discriminator update counts, with the same speaker, architecture,
waveform window, validation chapters and inference settings.

## Inventory and protocol

Use the six previously audited books and the existing Piper extractor.
Export all 10,703 eligible, punctuation-terminated utterances between
2 and 8.5 seconds from inventory chapters. The pool contains 13.473
hours of 22.05 kHz mono PCM. Verify the CSV, recording hashes and sample
counts. Keep the frozen corpus exclusions and development tracks out of
the pool.

Rank chapters within each book by SHA-256 under
`vits-full-inventory-v1:validation-chapter:{track}` and withhold the
lowest two from both continuations. From each withheld chapter, take
eight fixed examples for the shared internal validation. In the fitting
chapters, the quarter arm uses the lowest-ranked fourth within each
book under `vits-full-inventory-v1:quarter:{id}`. Rounding is upward.
The full arm includes all fitting examples. The quarter arm is a strict
subset of the full arm and approximately preserves its book mixture.

| Split | Utterances | Chapters | Hours | Normalized word types | Adjacent word pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter | 2,414 | 115 | 3.024 | 5,004 | 19,844 |
| Full | 9,646 | 115 | 12.137 | 9,628 | 60,673 |
| Shared validation | 96 | 12 | .129 | 622 | 1,187 |

The previous parent inventory includes 39 of the 96 internal validation
examples. Chapter isolation applies to both continuations. The audiobook
panels provide the independent generalization check. Prepare one Piper
cache for both arms. Both use the same normalized text, British English
phonemizer and spectral analyzer.

## Fitting

Start both arms from the same epoch-three checkpoint of the longer
waveform study. Load its generator and discriminator weights strictly
and start fresh optimizers. Use seed 1041, BF16 and length-bucketed
batches of eight on the RTX 3060. Use 24,576 samples per adversarial
window, with constant generator and discriminator learning rates of
.00007 and .00006. The constant rates keep the schedule equal even
though the corpora reach epoch boundaries at different updates.

Continue both for 480 batches, which is 480 updates of each optimizer
and 3,840 decoder windows, about 1.19 hours of sampled waveform. Save
checkpoints every 160 batches. Lightning's checkpoint counter includes
both optimizers, so batch 160 is `step-0320.ckpt` and batch 480 is
`step-0960.ckpt`. The held comparison uses both predeclared checkpoints.
The update budget samples part of the larger inventory in this screen.

The quarter fit takes 340 seconds including preparation of the shared
Piper cache. The full fit reuses the cache and takes 287 seconds. Peak
PyTorch CUDA allocation is 5,171 and 5,167 MiB respectively. Both runs
write checkpoints at the exact planned update counts. All 2,822 WAVs
from the earlier parent inventory are retained byte for byte in the
larger source pool before splitting.

## Internal reconstruction and prediction

The shared 96-example validation has native cropped Mel L1 of .4325,
.4399 and .4264 for the quarter arm and .4344, .4406 and .4424 for the full
arm at batches 160, 320 and 480. In addition, take four fixed validation
examples per book and measure whole-utterance reconstructions and
predictions. The posterior sees recorded audio. The aligned text prior
receives the same recorded clock. The free text prior uses its own
duration prediction and zero sampling noise.

| Reader | Posterior Mel L1 | Aligned text-prior Mel L1 | Free text / recorded duration |
| --- | ---: | ---: | ---: |
| Parent | .42386 | .72421 | .70362 |
| Quarter 160 | .42626 | .71498 | .70413 |
| Full 160 | .42046 | .71974 | .68883 |
| Quarter 480 | .42311 | .73731 | .73134 |
| Full 480 | .42101 | .74380 | .72476 |

The larger inventory lowers the whole-utterance posterior error by
.00580 and .00210 at the two budgets. Aligned prior error is .00476
and .00649 higher. The final free prior remains shorter than the
recording with both inventories.

## Held narration

Reserve nine previously unused Secret Agent paragraphs from sections
11, 12 and 14 by the lowest ranks of
`vits-full-inventory-v1:{section}:{index}` within a 55–142-word interval.
Reuse the eight fixed Seacole paragraphs. Freeze all six outputs on
both books before scoring either reference. All 17 passages align.
There are 883 common words in Secret Agent and 1,550 in Seacole, out
of 884 and 1,551 respectively. F0 uses 4,615 and 8,586 common voiced
points. Strong HNR uses 1,902 and 3,552 points.

Each pair in the table gives Secret Agent / Seacole. Word time ratios
compare the sum of the matched word durations with the original. The
median absolute word duration error is 20 ms for Cori + Vocos and
40 ms for every VITS reader on both books.

| Reader | Median word Mel (dB) | Median F0 error (cents) | Word time ratio | Impulse flags |
| --- | ---: | ---: | ---: | ---: |
| Cori + Vocos | 5.212 / 5.024 | 120.83 / 92.60 | 1.018 / .998 | 7 / 10 |
| VITS parent | 5.789 / 5.614 | 122.83 / 107.56 | .817 / .810 | 7 / 10 |
| Quarter 160 | 5.717 / 5.629 | 128.30 / 104.96 | .833 / .822 | 6 / 7 |
| Full 160 | 5.777 / 5.660 | 131.55 / 114.69 | .806 / .799 | 12 / 12 |
| Quarter 480 | 5.676 / 5.570 | 129.90 / 106.24 | .844 / .838 | 12 / 16 |
| Full 480 | 5.637 / 5.602 | 124.60 / 103.39 | .841 / .836 | 21 / 27 |

The larger inventory changes mean F0 error against the quarter arm
by +6.74 cents [−3.35, +17.66] and +7.22 [+3.63, +10.46] at
160 batches. At 480 the changes are −12.71 [−22.70, −3.81] and
−6.22 [−8.45, −4.14]. Weight passages equally and resample them
10,000 times with seed 1041 for the descriptive 95% intervals.
The experiment uses one training seed.

At 480 batches the mean Mel change against the quarter arm is −.018
dB [−.083, +.041] in Secret Agent and +.022 dB [−.006, +.051] in
Seacole. The paired HNR and word-duration effects are also uncertain.
Both final fits improve mean duration error by about 5–6 ms over the
VITS parent. The full arm's matched words still run about 16% shorter
than the original, and the impulse detector flags more events than in
the quarter arm. An impulse flag is a candidate for listening review.

The F0 gain from broader coverage appears at the later checkpoint.
Cori + Vocos retains lower word spectral and timing errors. The default
reader keeps its prior checkpoint. Queue two blind new-text comparisons
of quarter 480 against full 480. Retain level-matched local auditions
of `512-104`, `514-201`, `718-020` and `719-016`, the passage extremes
by the final Mel difference between the two inventory sizes.

## Standalone CPU playback

Synthesize new prompts about a library closing and a missing courier.
The quarter and full 480-batch ONNX exports produce 8.776 and 8.625
seconds of audio across the two WAVs in 2.18 and 2.45 seconds on CPU.
In the separate Piper CLI stream, first PCM arrives after 1.62 and 2.00
seconds respectively with stdin still open. The fragmented and single
input streams match each other byte for byte. The session omitted the
audio tool output for direct listening.

The 369 unit tests and 48 frozen corpus cut checks pass. Regenerating
the split after strengthening its inventory guard produces identical
indices and hashes.

## Reproduction

Use the pinned [Piper pilot environment](neural-vits-pilot.md#environment-and-fitting).

```sh
. local/env.sh
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD" OMP_NUM_THREADS=2
r=local/vits-full-inventory
parent=local/vits-waveform-coverage/window-32768/metrics/version_1/checkpoints/coverage-02.ckpt
mkdir -p "$r/onnx"
python -m training.corpus.vits_data local/cori-speech "$r/data" \
    --per-book 3000 --seed 418 --cap-by-availability
python -m experiments.neural.vits_inventory_scale split "$r/data" "$r/split.json"
for arm in quarter full; do
    python -m experiments.neural.vits_inventory_scale fit \
        "$parent" "$r/data" "$r/cache" "$r/split.json" "$r/$arm" "$arm"
    for batch in 160 480; do
        printf -v step '%04d' "$((2*batch))"
        model="$r/onnx/$arm-$batch.onnx"
        python -m piper_tts.train.export_onnx \
            --checkpoint "$r/$arm/checkpoints/step-$step.ckpt" --output-file "$model"
        cp "$r/$arm/config.json" "$model.json"
    done
done
python -m experiments.neural.vits_inventory_scale diagnose \
    "$r/data" "$r/cache" "$r/split.json" "$r/diagnostics.json" \
    --model parent "$parent" \
    --model quarter-160 "$r/quarter/checkpoints/step-0320.ckpt" \
    --model full-160 "$r/full/checkpoints/step-0320.ckpt" \
    --model quarter-480 "$r/quarter/checkpoints/step-0960.ckpt" \
    --model full-480 "$r/full/checkpoints/step-0960.ckpt"
```

Create both panels with `willows_panel.panel`. Use the
[full-inventory Secret Agent protocol](../protocols/secret-agent-vits-full-inventory.json)
and the [VITS text-prior Seacole protocol](../protocols/seacole-vits-text-prior.json).
Call `vits_panel.freeze` with the .35 seed 853 Cori + Vocos comparator,
`local/vits-waveform-coverage/onnx/vits-epoch-3.onnx` and the four new
ONNX files. Use zero waveform and duration noise, `.4` seconds of
sentence silence and the parent length scale of `1.0` on all VITS
checkpoints. Verify both frozen manifests before opening either
reference. Locate the Secret Agent excerpts with
`willows_score.references` and the pinned `small-en` model. Reuse the
Seacole references under `local/vits-text-prior/seacole-reference`.
Use `vits_panel.alignment_input` and `training.corpus.realign_book.realign`
with the common UK dictionary and the pinned MFA model.
