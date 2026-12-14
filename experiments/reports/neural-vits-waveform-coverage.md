# VITS continuation with longer waveform windows

The [matched VITS window study](neural-vits-window-pacing.md) reduced impulse
flags with 16,384 samples and found mixed effects on the word spectrum.
The [inventory expansion](neural-vits-corpus-diversity.md) improved some
reserved readings at 728 further batches. Those runs exposed the decoder to
less than one inventory pass worth of random waveform windows. Test a larger
continuation and compare the text-predicted audio with teacher-forced
reconstruction to identify which part of the model is still limiting quality.

## Inventory and fitting

Warm-start all 784 tensors from the seed-418 expanded-inventory checkpoint
at its scheduled batch 728. The preceding warm start and fit use the same
Piper medium architecture and British English phoneme map. Keep the reader
as a single-speaker model. The continuation uses only Cori's audited
inventory, with six source books. Retain the earlier SHA-256 ranking and
sample up to 512 complete utterances per book. A Guide to Men contributes all
262 eligible utterances. The other five contribute 512 each. All 1,536 WAVs
from the starting run appear byte for byte in the larger set.

The archive contains 2,822 utterances from 126 inventory chapters and
3.630 hours of speech at 22.05 kHz. Verify every PCM hash and length,
the retained subset, and the excluded track lists. The manifest's SHA-256
is `1502c5c780921b6dcb0f79671f58799c6698454dd2628d776a6a6454c568d333`.
Piper selects a 5 percent internal validation split and 24 examples for
its full-utterance decoder reconstruction diagnostic. These internal splits
are sampled by utterance, while all held audiobook measurements use
separate chapters.

Use 32,768-sample windows (1.486 s), batch size eight and BF16 on an RTX 3060.
Start fresh optimizers at .00007 for the generator and .00006 for the
discriminator, with .995 epoch decay. Save every epoch and evaluate
epochs one and three against the initial checkpoint and Cori + Vocos.
The continuation changes the inventory, waveform coverage and update budget
together. It tests the combined recipe.

The three checkpoints contain 332, 664 and 996 training batches. The
waveform windows expose about 3.29 hours of decoder input, roughly one
pass over the fitting waveform. The entire run took about 12 minutes
from the first trainer configuration. A device sample showed 93 percent
GPU utilization and 6,975 MiB in use. The training process received
SIGTERM near the start of the third epoch. Restore the epoch-two
checkpoint with both optimizer states and run epoch three. The final
weights and metrics are from that resumed run.

Validation Mel L1 (epochs one through three) is .4461, .4451 and .4433.
Piper's full-utterance reconstruction diagnostic is .4364, .4369 and
.4339. These are internal reconstruction metrics at the native analyzer
scale.

## Inventory reconstruction versus prediction

Select four utterances per book from the additions to the starting
inventory, in SHA-256 order under `vits-diagnose-v1:{id}`. Use their
original phoneme IDs and cached training spectrograms. In the posterior
path, decode the mean latent inferred from the recording. In the aligned
prior path, let the training aligner place the text prior on the recorded
clock, take the text prior mean on that clock, and decode it through the same
inverse flow and waveform generator. The alignment samples the posterior
with the same per-example seed at every checkpoint. The independent
text-only path uses the inferred durations and zero noise. Its length is
compared with the original example without inserted sentence gaps.
The aligned paths report native Mel L1 on their common sample span and
F0 and HNR errors at shared times. This is a diagnostic on inventory
material. Only the later held evaluation measures generalization from text.

| Checkpoint | Posterior Mel L1 | Aligned text-prior Mel L1 | Posterior / aligned F0 error, cents | Posterior / aligned strongly voiced HNR error, dB | Free text / recorded duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start | .43213 | .75952 | 13.88 / 132.92 | 2.079 / 2.996 | .712 |
| Epoch 1 | .42695 | .75430 | 11.73 / 107.34 | 1.980 / 2.875 | .689 |
| Epoch 2 | .42492 | .73242 | 12.00 / 106.71 | 1.984 / 2.927 | .691 |
| Epoch 3 | .42403 | .73161 | 11.35 / 105.32 | 2.086 / 2.907 | .688 |

Spectral error and duration ratios are averaged across the 24 examples.
F0 and harmonicity are the medians of the per-example medians on
shared time points. The aligned prior's pitch error falls by about
28 cents while the posterior's pitch error falls by about 3 cents.
A substantial pitch and spectrum gap remains when both routes render on
the same recorded clock. The text-only duration ratio also decreases.

## Reserved narration

Predeclare 12 [new passages from The Scarlet Letter](../protocols/scarlet-letter-vits-waveform-coverage.json)
across archive sections 6, 13 and 26. Take the four lowest SHA-256
ranks per section among previously unselected paragraphs of 60–135
words, with `vits-waveform-coverage-v1:{section}:{index}` as the
ranking input. Repeat on the 12 [Secret Agent paragraphs](../protocols/secret-agent-word-spectral-calibration.json).
Verify frozen outputs of all four readers on both panels before
accessing the reference again. Use the same UK MFA model and
dictionary across readers, and compare common words. Voice synthesis
uses zero noise and .4 seconds of sentence silence in VITS.

All 24 passages align. Each reader matches all 1,302 Scarlet Letter words
and 1,047 Secret Agent words. The pooled pitch medians use the 7,065 and
5,498 points voiced in the original and every reader.

| Panel and reader | Mel median / P90, dB | Common F0, cents | Timing median / P90, ms | Matched word time ratio | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scarlet Letter, Cori + Vocos | 5.18 / 7.23 | 103.39 | 30 / 80 | .971 | 15 |
| Scarlet Letter, VITS start | 5.93 / 8.08 | 123.71 | 50 / 140 | .814 | 26 |
| Scarlet Letter, epoch 1 | 5.91 / 8.04 | 119.44 | 50 / 150 | .796 | 34 |
| Scarlet Letter, epoch 3 | 5.89 / 8.17 | 119.44 | 50 / 159 | .791 | 11 |
| Secret Agent, Cori + Vocos | 5.29 / 7.23 | 107.57 | 20 / 80 | .995 | 13 |
| Secret Agent, VITS start | 5.87 / 7.82 | 126.42 | 40 / 130 | .831 | 24 |
| Secret Agent, epoch 1 | 5.83 / 7.94 | 120.83 | 40 / 140 | .816 | 21 |
| Secret Agent, epoch 3 | 5.82 / 7.97 | 121.12 | 40 / 140 | .809 | 5 |

The final VITS checkpoint produces 16 impulse flags in total against
50 at the start. These signal flags identify places to review in the
audio. Pooled median Mel and common F0 errors fall slightly, and the
Mel tails increase. Equal-weight passage mean Mel changes from start to
epoch three by +.007 dB [−.044, +.057] on Scarlet Letter and +.050 dB
[+.006, +.103] on Secret Agent. Mean duration error increases by
5.54 ms [+4.80, +6.24] and 4.79 ms [+3.99, +6.00], respectively.
The descriptive intervals use 10,000 paired draws with seed 418.

Cori + Vocos has lower central spectral, pitch and timing errors on
both books. The inventory diagnostic shows that the VITS waveform
decoder can reconstruct substantially better acoustics than the text
prior supplies, even when the aligner fits the prior to the recorded
clock. The additional waveform exposure improves the isolated impulse
measure and yields mixed generalization from text. Keep this continuation
as an experimental reader.

## CPU playback and listening

The final ONNX export generates 8.033 s across two new prompts in
1.781 s on CPU including model load. Open-pipe playback emits PCM after
1.512 s. Fragmented and complete input produce the same 371,896 bytes.

Two blinded active-level matched comparisons contrast the starting and
final VITS checkpoints on fresh prose about a ticket app and a missing
charger. Level-matched held excerpts include the largest and smallest
final spectral gains on each book, `606-026` and `606-000` on Scarlet
Letter and `512-062` and `515-007` on Secret Agent. The audio interface
omitted the direct samples offered for listening. Audible quality remains
unverified.

## Reproduction

Use the [Piper pilot environment](neural-vits-pilot.md#environment-and-fitting)
and the unmodified starting [expanded inventory](neural-vits-corpus-diversity.md).
The Piper tag is `6383ff2c30fcae15d2a6a32aab6e9ebb5cd82d84`.

```bash
. local/env.sh
r=local/vits-waveform-coverage
prior=local/vits-diversity
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"
mkdir -p "$r"
python -m training.corpus.vits_data local/cori-speech "$r/data" \
    --per-book 512 --seed 418 --cap-by-availability
python - "$prior/segment-8192/metrics/version_0/checkpoints/last.ckpt" "$r/expanded-weights.ckpt" <<'PY'
from pathlib import PosixPath
import sys
import torch

with torch.serialization.safe_globals([PosixPath]):
    state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
assert state["epoch"] == 3 and state["global_step"] == 1456
torch.save({"state_dict": state["state_dict"]}, sys.argv[2])
PY

out="$r/window-32768"
mkdir -p "$out"
OMP_NUM_THREADS=2 python -u -c '
from lightning.pytorch.callbacks import ModelCheckpoint
import piper_tts.train.__main__ as trainer

trainer._default_callbacks = lambda: [
    ModelCheckpoint(save_top_k=-1, every_n_epochs=1, filename="coverage-{epoch:02d}",
                    save_last="link", auto_insert_metric_name=False),
]
trainer.main()
' fit --seed_everything 418 \
    --data.voice_name cori-inventory --data.espeak_voice en-gb-x-rp \
    --data.csv_path "$r/data/train.csv" --data.audio_dir "$r/data/audio" \
    --data.cache_dir "$r/cache" --data.config_path "$out/config.json" \
    --data.trim_silence false --data.batch_size 8 --data.length_bucketing true \
    --data.num_workers 2 --data.num_test_examples 24 --data.validation_split 0.05 \
    --model.sample_rate 22050 --model.segment_size 32768 \
    --model.warmstart_ckpt "$r/expanded-weights.ckpt" \
    --model.learning_rate .00007 --model.learning_rate_d .00006 \
    --model.lr_decay .995 --model.lr_decay_d .995 --model.mos_metric none \
    --trainer.accelerator gpu --trainer.devices 1 --trainer.precision bf16-mixed \
    --trainer.max_epochs 3 --trainer.log_every_n_steps 25 \
    --trainer.enable_progress_bar false --trainer.enable_model_summary false \
    --trainer.logger lightning.pytorch.loggers.CSVLogger \
    --trainer.logger.save_dir "$out" --trainer.logger.name metrics \
    --trainer.default_root_dir "$out"

ckpt="$out/metrics/version_0/checkpoints"
python -m experiments.neural.vits_coverage_diagnostics \
    "$r/data" "$prior/data" "$r/cache" "$r/diagnostics.json" \
    --model start "$prior/segment-8192/metrics/version_0/checkpoints/last.ckpt" \
    --model epoch-1 "$ckpt/coverage-00.ckpt" --model epoch-3 "$ckpt/coverage-02.ckpt"
mkdir -p "$r/onnx"
for epoch in 1 3; do
    name="$r/onnx/vits-epoch-$epoch.onnx"
    printf -v index '%02d' "$((epoch-1))"
    python -m piper_tts.train.export_onnx \
        --checkpoint "$ckpt/coverage-$index.ckpt" --output-file "$name"
    cp "$out/config.json" "$name.json"
done
```

Use `vits_panel.freeze` on both protocols before reading the references.
Pass the anchor .35 seed 853 Vocos reader and three Piper models
`vits-start`, `vits-epoch-1` and `vits-epoch-3`. The first ONNX model is
`local/vits-diversity/onnx/expanded-8192.onnx`. Use the
[split-chapter locator](neural-word-spectral-calibration.md#reserved-readings)
`willows_score.references` on the new Scarlet Letter panel with Whisper
small.en, and reuse `local/word-spectral-calibration/secret-scored` for
Secret Agent. Run `vits_panel.alignment_input` followed by
`training.corpus.realign_book.realign` with the UK dictionary and MFA
acoustic model. Bootstrap the difference between paired passage means
on the common word indices with seed 418.

For the observed resume, pass
`--ckpt_path "$out/metrics/version_0/checkpoints/coverage-01.ckpt"`
with the same training arguments. The final checkpoint is then
`$out/metrics/version_1/checkpoints/coverage-02.ckpt`.
