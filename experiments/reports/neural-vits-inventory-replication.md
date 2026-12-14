# Replicating the VITS inventory-size screen

The [first inventory comparison](neural-vits-full-inventory.md) found
lower F0 error at 480 batches with a larger fitting pool. Mel and
timing differences were uncertain. The larger pool also increased
the number of isolated-impulse detector flags. Repeat the 480-batch
comparison at seed 1042 and evaluate both seeds on the same texts.

## Matched training and test panels

Reuse the exact 3.024-hour and 12.137-hour nested fitting sets, the 96
shared validation examples, the Piper cache and the same epoch-three
parent checkpoint. Fit the generator and discriminator with the same
constant learning rates, batches of eight, BF16 and 24,576-sample
windows. Both arms see 480 batches, or 3,840 waveform windows. The
new seed changes training draws and stochastic operations. The split
and initial weights match the first comparison byte for byte.

Seed 1042 completes the quarter and full arms in 292 and 302 seconds
with peak CUDA allocations of 5,179 and 5,254 MiB. Both runs reuse the
existing cache and save the planned batch-160, -320 and -480 weights.
The shared validation Mel L1 at those checkpoints is .4316, .4423 and
.4414 for the quarter arm and .4364, .4388 and .4348 for the full arm.

Repeat on the original [Secret Agent](../protocols/secret-agent-vits-full-inventory.json)
and [Seacole](../protocols/seacole-vits-text-prior.json) panels. Add nine
[previously unused Secret Agent paragraphs](../protocols/secret-agent-vits-inventory-replication.json)
from sections 11, 12 and 13. Select the lowest three SHA-256 ranks of
`vits-inventory-replication-v1:{section}:{index}` per section, with 55–142
words and with normalized duplicates of earlier panels excluded.
Include Cori + Vocos, the VITS parent and the final quarter/full pair
for each seed. Freeze all six readers on all three panels before
reference scoring. Use zero duration and waveform noise, length scale
1.0 and .4 seconds of sentence silence for every VITS model.

Consider only common aligned reference words and shared F0 and HNR
support. The HNR comparison requires at least 10 dB in the reference.
Probe register separately by subtracting each reader's median signed
F0 error within a passage before measuring its remaining error. The
within-word motion diagnostic compares the changes between voiced
measurements three phase points apart. Report the two matched seed
differences and their average.
The descriptive intervals resample passages 10,000 times, using the
same sampled passages for both seeds. They measure passage uncertainty
conditional on these two training runs.

For the impulse diagnostic, map detector timestamps onto the aligned
phone intervals. Separate pauses, consonants, vowel edges and vowel
interiors. A vowel interior is at least 20 ms from its phone edges.
Report periodic flags separately. These locations support inspection of
the flagged audio.

Reprocessing the first screen alone reproduces its −12.71 and −6.22
cent F0 differences exactly. Removing a constant passage offset leaves
−4.74 and −4.31 cents. The within-word motion changes are −.35 and
−.67 cents with intervals spanning zero. The quarter/full detector
counts are 12/21 in Secret Agent and 16/27 in Seacole. Of these, 11/21
and 13/25 respectively lie in aligned consonants. The original has
131 and 189 consonant flags under the same detector. Compare those
counts descriptively and retain flagged segments for listening.

## Held results

All 26 passages align. There are 3,293 common words across the six
readers. The full-versus-quarter effects below weight passages equally.
The seed-specific estimates use the same shared voiced points within
each panel. The brackets give the paired passage bootstrap intervals.

| Panel | Words | Shared F0 points | F0 change at seed 1041 (cents) | F0 change at seed 1042 (cents) | Mean of both seeds (cents) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Secret Agent, first panel | 883 | 4,632 | −13.15 [−23.38, −3.86] | −8.03 [−17.24, +.05] | −10.59 [−20.16, −1.76] |
| Secret Agent, new panel | 859 | 4,707 | −8.81 [−19.13, +2.23] | −5.28 [−11.21, +.50] | −7.05 [−14.58, −.02] |
| Seacole | 1,551 | 8,516 | −6.16 [−8.46, −4.12] | −.38 [−2.49, +1.62] | −3.27 [−5.03, −1.53] |

The direction of the absolute F0 change agrees across both seeds on
all three panels. The second seed's estimates are smaller. After
removing a constant offset per passage, the two-seed differences
are −3.29 [−5.58, −1.08], −1.26 [−3.78, +.83] and −1.67
[−3.31, +.05] cents. Short-range within-word motion changes by −1.11,
+1.43 and −.15 cents, with the new Secret Agent panel showing an
increase of +1.43 [+.65, +2.28]. The absolute F0 gain is stronger
than the measured change in local inflection.

| Two-seed mean change, full vs quarter | Secret Agent, first | Secret Agent, new | Seacole |
| --- | ---: | ---: | ---: |
| Log-Mel error (dB) | −.027 [−.062, +.006] | −.015 [−.053, +.014] | +.027 [+.004, +.050] |
| HNR error (dB) | −.041 [−.153, +.087] | −.109 [−.166, −.043] | −.013 [−.077, +.047] |
| Word duration error (ms) | +.70 [+.01, +1.38] | −.03 [−.81, +.73] | +1.39 [+.74, +2.08] |

The larger models produce 82–85% of the reference matched-word time.
The Cori + Vocos comparator reaches about 100–102%.
Its median word error is 20 ms on each panel, compared with 30–40 ms
for the larger VITS fits. It also retains lower median Mel and F0 errors
on all three panels. Retain the current default checkpoint.

| Impulse flags, quarter → full | Secret Agent, first | Secret Agent, new | Seacole |
| --- | ---: | ---: | ---: |
| Seed 1041 | 12 → 21 | 10 → 21 | 16 → 27 |
| Seed 1042 | 7 → 5 | 11 → 8 | 17 → 6 |

Most of the changes are in consonants. The seed-1042 full arm has one
flag in a vowel interior across the three panels. The detector count
increase from the first fit reverses in the replication. Retain local
level-matched comparisons at `511-110`, `514-201`, `512-043`,
`511-058`, `715-001` and `719-005`, the passage extrema in the average
Mel difference between arms. Add two blind new-text pairs comparing
the seed-1042 quarter and full readers.

## Internal waveform and CPU checks

The whole-utterance reconstruction diagnostic uses the same 24 internal
examples as the first screen. The posterior sees recorded audio. The
aligned text prior uses the recorded clock. The free text prior predicts
its own clock with zero sampling noise.

| Seed 1042 reader | Posterior Mel L1 | Aligned text-prior Mel L1 | Free text / recorded duration |
| --- | ---: | ---: | ---: |
| Quarter 160 | .42376 | .71544 | .69503 |
| Full 160 | .42433 | .72985 | .70664 |
| Quarter 480 | .42336 | .74136 | .74182 |
| Full 480 | .42305 | .72809 | .75442 |

The full-inventory aligned-prior error at batch 480 improves against
quarter with seed 1042 and regresses with seed 1041. The reconstruction
differences after 480 batches are small for both seeds.

The new quarter and full ONNX exports read two contemporary prompts
about a clinic appointment and an oven. They synthesize 9.798 and
10.494 seconds of audio in 2.75 and 3.02 seconds on CPU. The separate
Piper CLI streams first PCM after 2.13 and 2.57 seconds with stdin open.
The fragmented and complete input streams match byte for byte. The
session omits audio tool output for direct listening. All 370 unit
tests pass.

## Reproduction

Use the [Piper environment](neural-vits-pilot.md#environment-and-fitting)
and the prepared inventory, split and cache from the first comparison.

```sh
. local/env.sh
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD" OMP_NUM_THREADS=2
d=local/vits-full-inventory
r=local/vits-inventory-replication
parent=local/vits-waveform-coverage/window-32768/metrics/version_1/checkpoints/coverage-02.ckpt
mkdir -p "$r/onnx"
for arm in quarter full; do
    python -m experiments.neural.vits_inventory_scale fit \
        "$parent" "$d/data" "$d/cache" "$d/split.json" "$r/$arm" "$arm" --seed 1042
    model="$r/onnx/$arm-1042.onnx"
    python -m piper_tts.train.export_onnx \
        --checkpoint "$r/$arm/checkpoints/step-0960.ckpt" --output-file "$model"
    cp "$r/$arm/config.json" "$model.json"
done
```

For the original panels, use `vits_panel.extend_frozen` to carry the
verified `cori`, `vits-parent`, `quarter-480` and `full-480` outputs from
the first screen, then add `quarter-1042` and `full-1042`. Freeze the
same six readers on the new panel. Use the original aligned references
for the two existing protocols and `willows_score.references` with the
pinned `small-en` locator for the new one. Reuse the first study's
chapter-level word timestamps for the same archive and locator, and
create fresh references for the new excerpt boundaries. Run `vits_panel.alignment_input`
and `training.corpus.realign_book.realign` as in the first comparison.
For each completed panel directory run the matched analysis.

```sh
python -m experiments.evaluation.vits_matched "$r/secret-new" "$r/secret-new.json" \
    --pair quarter-480 full-480 --pair quarter-1042 full-1042
```
