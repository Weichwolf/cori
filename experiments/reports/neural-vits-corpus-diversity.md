# VITS corpus diversity at a fixed update budget

The [window comparison](neural-vits-window-pacing.md) trained the same
VITS reader for 728 batches on 128 audited utterances per book. Duplicate
the corpus size for this comparison by taking the first 256 utterances
per book in the original seeded ranking. All 768 earlier cuts and WAV
hashes are retained. The expanded inventory contains 1,536 utterances
across the same six books, covering 1.993 hours against .994 hours.

| Inventory | Book chapters | Distinct words | Distinct adjacent word pairs |
| --- | ---: | ---: | ---: |
| 128 per book | 120 | 2,656 | 7,766 |
| 256 per book | 126 | 4,124 | 14,282 |

Both continuations use the pilot epoch-ten warm start, fresh optimizers,
seed 418, an 8,192-sample waveform window, a batch size of eight and
BF16. Four epochs of 182 batches match eight epochs of 91 batches.
The expanded run applies a .990025 learning-rate factor after each
182 updates, matching two factors of .995 at the shared boundaries.
The internal validation subset changes with the larger inventory.
Compare generalization on the same reserved text panels.

The expanded run completed all 728 batches in about 285 seconds on
the RTX 3060. A device snapshot during fitting showed 4,819 MiB in
use and 73% GPU utilization. The four internal validation mel losses
were .4517, .4572, .4611 and .4355. The final checkpoint was selected
before fitting.

Use the [pilot environment](neural-vits-pilot.md#environment-and-fitting)
and the [window fitting recipe](neural-vits-window-pacing.md). Set the
expanded corpus and use a separate cache and run directory. The trained
model is still a 22.05 kHz, single-speaker VITS-medium checkpoint.

```sh
r=local/vits-diversity
python -m training.corpus.vits_data local/cori-speech "$r/data" --per-book 256 --seed 418
```

Use the data flags and training overrides below with the same callback
configuration as the window study.

```sh
--data.csv_path "$r/data/train.csv" --data.audio_dir "$r/data/audio" \
--data.cache_dir "$r/cache" --data.config_path "$r/segment-8192/config.json" \
--model.warmstart_ckpt local/vits-duration/pilot-epoch-10-weights.ckpt \
--model.segment_size 8192 --trainer.max_epochs 4 \
--model.learning_rate .00010 --model.learning_rate_d .00008 \
--model.lr_decay .990025 --model.lr_decay_d .990025
```

## Held-text evaluation

The primary panel adds [Scarlet Letter sections 7 and 25](../protocols/scarlet-letter-inventory-scale.json)
to the VITS evaluation. Reuse Seacole XIX and Secret Agent XIII as
development replication panels. Include Cori + Vocos, the epoch-ten
starting reader and the matched smaller-corpus continuation. Freeze
all model audio before accessing reference audio. Carry the retained
development-panel waveforms and model metadata forward only after
verifying the old text and WAV hashes.

Export the final expanded checkpoint with
`python -m piper_tts.train.export_onnx` and copy the voice configuration
beside it as `expanded-8192.onnx.json`. The primary panel is reproducible
with the shared Piper evaluation command.

```sh
python -m experiments.evaluation.vits_panel \
    local/cori-speech/catalog-92/sources/scarlet-letter-v2/book.txt "$r/scarlet" \
    --edition scarlet-letter --protocol experiments/protocols/scarlet-letter-inventory-scale.json \
    --baseline local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt \
    --piper epoch-10 local/vits-piper/onnx/epoch-10.onnx \
    --piper segment-8192 local/vits-duration/onnx/segment-8192.onnx \
    --piper expanded-8192 "$r/onnx/expanded-8192.onnx" \
    --aligned-reference local/corpus-scale/scored
```

The development protocols and aligned references are the same as in the
window study. The evaluation runner uses `extend_frozen` for exact reuse
of their three comparators, then applies the same UK MFA alignment to the
new and old variants together.

## Results

Reference eligibility retained 13 Scarlet Letter, eight Seacole and six
Secret Agent paragraphs. All four readers match the same 2,378 words.

| Set | Reader | Mel median / P90 (dB) | F0 median (cents) | Voiced coverage | Duration median / P90 (ms) | Word time ratio | Impulse flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scarlet Letter | Cori + Vocos | 5.25 / 7.36 | 126.73 | 88.5% | 20 / 90 | .993 | 5 |
| Scarlet Letter | Pilot | 6.04 / 7.93 | 137.01 | 83.8% | 50 / 150 | .797 | 27 |
| Scarlet Letter | 128 per book | 6.04 / 7.88 | 138.57 | 81.8% | 40 / 130 | .845 | 19 |
| Scarlet Letter | 256 per book | 5.96 / 8.15 | 134.97 | 84.2% | 50 / 130 | .826 | 16 |
| Seacole | Cori + Vocos | 5.06 / 7.09 | 88.80 | 90.8% | 20 / 80 | 1.009 | 4 |
| Seacole | Pilot | 5.88 / 7.96 | 114.69 | 85.8% | 40 / 130 | .814 | 16 |
| Seacole | 128 per book | 5.72 / 7.98 | 120.83 | 84.0% | 40 / 120 | .860 | 12 |
| Seacole | 256 per book | 5.79 / 8.00 | 111.73 | 85.0% | 40 / 120 | .846 | 20 |
| Secret Agent | Cori + Vocos | 5.27 / 7.39 | 111.73 | 91.8% | 20 / 90 | .979 | 6 |
| Secret Agent | Pilot | 6.03 / 8.31 | 128.30 | 86.4% | 60 / 170 | .767 | 6 |
| Secret Agent | 128 per book | 5.95 / 8.31 | 131.55 | 86.4% | 40 / 150 | .821 | 11 |
| Secret Agent | 256 per book | 5.81 / 8.14 | 116.23 | 86.7% | 50 / 157 | .804 | 5 |

Relative to 128 examples per book, the expanded model reduces the
median F0 error on all three panels. On the primary panel, the trend
persists on 5,022 pitch points voiced by every reader and the original.
The continuation medians are 137.01 and 135.47 cents on that common
support. Cori + Vocos reaches 126.73 cents on the same points.

On matched words, mean mel error with equal paragraph weights drops by
.053 dB on Scarlet Letter and .126 dB on Secret Agent. The corresponding
95% paragraph bootstrap intervals for the reduction are [.001, .110]
and [.069, .189] dB, with 10,000 draws at seed 418. Seacole is uncertain
at .022 dB [−.035, .071]. The Scarlet Letter 90th-percentile mel error
rises from 7.88 to 8.15 dB. Median absolute word-duration error rises
by 10 ms on Scarlet Letter and Secret Agent. Voicing coverage improves
in each set.

The matched seed-419 replication shows a smaller and less consistent
benefit. The table shows pooled medians on the same reference words
using the same alignment run for both seeds.

| Set | Seed | F0 cents, small to large | Mel dB, small to large | Timing ms, small to large |
| --- | ---: | ---: | ---: | ---: |
| Scarlet Letter | 418 | 138.57 → 134.97 | 6.04 → 5.97 | 40 → 50 |
| Scarlet Letter | 419 | 142.37 → 134.27 | 5.90 → 6.03 | 40 → 40 |
| Seacole | 418 | 121.11 → 111.73 | 5.72 → 5.79 | 40 → 40 |
| Seacole | 419 | 116.23 → 116.76 | 5.77 → 5.84 | 40 → 40 |
| Secret Agent | 418 | 131.55 → 115.46 | 5.96 → 5.83 | 40 → 50 |
| Secret Agent | 419 | 121.11 → 130.23 | 5.97 → 5.91 | 40 → 50 |

Scarlet Letter pitch and Secret Agent mel improve at both seeds.
Timing worsens at both seeds on Secret Agent. The expanded inventory
effect varies by seed and passage set. Cori + Vocos has the lowest
pooled median F0, mel and timing errors in the seed-418 comparison.

## CPU playback and blind comparisons

The expanded model generated 19.65 seconds across four newly written
prompts in 2.16 seconds on CPU including model load. The smaller inventory
model generated 19.97 seconds in the same time. The expanded export
returned PCM after 1.56 seconds while the text pipe stayed open. All
510,136 bytes agreed with the same input sent in one call.
One listener completed the four level-matched, randomly ordered pairs.
The seed-418 expanded model won two, the smaller model won one, and
one tied. The pairs compare the two trained checkpoints on those
prompts. This session has no direct audio input.
