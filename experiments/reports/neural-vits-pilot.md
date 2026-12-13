# Warm-started Piper VITS comparison

Test an end-to-end waveform model alongside Cori's existing
duration, prosody, mel and Vocos pipeline. Use Piper 1.9.0
(`6383ff2c30fcae15d2a6a32aab6e9ebb5cd82d84`) and the
[medium LJSpeech checkpoint](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main/en/en_US/ljspeech/medium)
(`dcf2449bdbdaad09256a08dfac211c59f6b36ce8d3f244fd844a9eb1d7384c7c`).
The starting weights were trained on [Linda Johnson's recordings](https://keithito.com/LJ-Speech-Dataset/).
All subsequent updates use Cori Samuel's LibriVox inventory only.

Pick 128 utterances per book from the four original inventories,
Secret Agent and Seacole. These yield 768 complete sentences or
punctuation-bounded clauses and 0.994 hours at 22.05 kHz. Join only
contiguous aligned clauses and keep spans of 2.0–8.5 seconds. Rank
each book's utterances by the SHA-256 hash of the sample ID and seed.
Archive the book, global track, original sample offsets, transcript
and WAV hash for each cut. Exclude the four acoustic development
tracks and all corpus holdouts.

Start a fresh optimizer from the matching 784 tensors. Use eSpeak
`en-gb-x-rp`, seed 418, a batch size of eight and a 5% internal
validation split. Train both generator and discriminator for ten
epochs using BF16 mixed precision. The generator learning rate is
.00015 and the discriminator rate is .0001, with .995 per-epoch
decay. Keep the original 8,192-sample decoder window. This budget
exposes about .81 passes over the sampled waveform, making it an
initial adaptation check. [Piper training documentation](https://github.com/OHF-Voice/piper1-gpl/blob/v1.9.0/docs/TRAINING.md)

## Environment and fitting

Install `piper-tts[train]==1.9.0` in a Python 3.13 environment with
CUDA PyTorch. Use `standard-aifc`, `standard-sunau`, `standard-chunk`
and `audioop-lts` for the librosa audio imports on Python 3.13.
Build Piper's alignment extension from the matching source tag using
`build_monotonic_align.sh`. Copy the resulting shared object under
`piper_tts/train/vits/monotonic_align/monotonic_align/` in the
installed package. Keep upstream worktrees and pip dependencies
under ignored `local/`.

Use `torch.load(..., weights_only=True)` with `PosixPath` allowlisted
under `pathlib.PosixPath` to read the verified starting checkpoint.
Save only its `state_dict` in the local warm-start file. The Piper
1.9.0 default callback monitors `val_mos` even when the MOS model
is disabled. Filter out that callback as shown below. The pilot
completed one epoch before encountering this callback error, then
resumed with the saved model and optimizer states. Its validation
used the raw mel loss.

```bash
. local/env.sh
r="$PWD/local/vits-piper"
python -m training.corpus.vits_data local/cori-speech "$r/data" \
    --per-book 128 --seed 418
python -c '
import piper_tts.train.__main__ as trainer
defaults = trainer._default_callbacks
trainer._default_callbacks = lambda: [
    callback for callback in defaults()
    if getattr(callback, "monitor", None) != "val_mos"
]
trainer.main()
' fit --seed_everything 418 \
    --data.voice_name cori-inventory --data.espeak_voice en-gb-x-rp \
    --data.csv_path "$r/data/train.csv" --data.audio_dir "$r/data/audio" \
    --data.cache_dir "$r/cache" --data.config_path "$r/config.json" \
    --data.trim_silence false --data.batch_size 8 --data.length_bucketing true \
    --data.num_workers 2 --data.num_test_examples 0 --data.validation_split 0.05 \
    --model.sample_rate 22050 --model.warmstart_ckpt "$r/base/ljspeech-weights.ckpt" \
    --model.learning_rate .00015 --model.learning_rate_d .0001 \
    --model.lr_decay .995 --model.lr_decay_d .995 --model.mos_metric none \
    --trainer.accelerator gpu --trainer.devices 1 --trainer.precision bf16-mixed \
    --trainer.max_epochs 10 --trainer.default_root_dir "$r/run" \
    --trainer.logger lightning.pytorch.loggers.CSVLogger \
    --trainer.logger.save_dir "$r/run" --trainer.logger.name metrics
```

The RTX 3060 completed 910 batches across ten epochs. The steady
epoch time was about 36 seconds, excluding restart. A device
snapshot during fitting showed 4,802 MiB used and 95% utilization.
Internal mel validation losses by epoch were .4699, .4596, .4837,
.4474, .4681, .4669, .4784, .4781, .4709 and .4556. Evaluate the first
and last epochs as scheduled. Each ONNX export occupies 63.5 MB.

```bash
mkdir -p "$r/onnx"
checkpoints=(
    "$r/run/metrics/version_0/checkpoints/epoch=0-val_mel=0.4699.ckpt"
    "$r/run/metrics/version_1/checkpoints/last.ckpt"
)
epochs=(01 10)
for index in "${!epochs[@]}"; do
    epoch=${epochs[index]}
    ckpt=${checkpoints[index]}
    python -m piper_tts.train.export_onnx --checkpoint "$ckpt" \
        --output-file "$r/onnx/epoch-$epoch.onnx"
    cp "$r/config.json" "$r/onnx/epoch-$epoch.onnx.json"
done
```

The paths reflect the pilot's resumed run. For a single uninterrupted
run, locate both checkpoints in the same Lightning run directory.

## Reserved audiobook passages

Compare VITS with the .35 spectral-anchor Cori reader from the
[Vocos study](neural-vocos-band-anchor.md). Freeze the text and all three
complete readings before opening the aligned references. Piper uses zero
decoder and duration noise with .4 seconds of sentence silence. Align all
readings with the same UK dictionary and MFA model. The comparison reused
development passages from Seacole XIX and The Secret Agent XIII, with complete
reference word alignment for eight and six paragraphs respectively. Two
additional Secret Agent paragraphs lacked an eligible reference alignment.

```bash
src=local/cori-speech/catalog-92/sources
models=(--baseline local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
    --piper epoch-01 "$r/onnx/epoch-01.onnx"
    --piper epoch-10 "$r/onnx/epoch-10.onnx")
python -m experiments.evaluation.vits_panel "$src/seacole/book.txt" "$r/seacole" \
    --edition seacole --protocol experiments/protocols/seacole-vocos-projection-parts.json \
    --aligned-reference local/vocos-projection-parts/seacole-scored "${models[@]}"
python -m experiments.evaluation.vits_panel "$src/secret-agent-v2/book.txt" "$r/secret" \
    --edition secret-agent --protocol experiments/protocols/secret-agent-vocos-band-anchor.json \
    --aligned-reference local/vocos-band-anchor/secret-scored "${models[@]}"
```

The table uses pooled word medians and pitch points voiced in both the
model and reference. All 895 Seacole and 524 Secret Agent words match
across all three models.

| Passage set | Reader | Mel distance median / P90 (dB) | F0 error median (cents) | Voiced coverage | Word duration error median / P90 (ms) | Word time ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Seacole | Cori + Vocos | 5.06 / 7.08 | 88.80 | 90.9% | 20 / 80 | 1.009 |
| Seacole | VITS epoch 1 | 6.44 / 8.43 | 129.90 | 86.9% | 70 / 180 | .715 |
| Seacole | VITS epoch 10 | 5.88 / 7.96 | 114.69 | 85.9% | 40 / 130 | .814 |
| Secret Agent | Cori + Vocos | 5.27 / 7.39 | 111.73 | 91.7% | 20 / 90 | .978 |
| Secret Agent | VITS epoch 1 | 6.71 / 8.72 | 134.27 | 87.3% | 80 / 220 | .677 |
| Secret Agent | VITS epoch 10 | 6.05 / 8.32 | 128.30 | 86.2% | 60 / 170 | .767 |

Epoch 10 improves mean word mel and timing errors over epoch 1 in all
14 paragraphs. Cori + Vocos retains a mean mel advantage of .78 dB
in Seacole and .70 dB in Secret Agent with equal paragraph weights.
A 10,000-draw paragraph bootstrap at seed 418 gives intervals
of [.67, .88] dB and [.62, .78] dB within these reused chapters.
Restricting pitch to the same points voiced by every model and the original
retains the F0 ordering. For Cori, epoch 1 and epoch 10 the medians are
87.68, 129.90 and 114.69 cents on 5,248 Seacole points and 111.73, 134.97
and 128.30 cents on 2,676 Secret Agent points. The last VITS checkpoint
has 16 isolated-impulse flags in Seacole and six in Secret Agent.
These signal flags identify clips for listening. The highest median
mel errors for epoch 10 occur in `719-002` and `515-006`.

## Contemporary prompts and CPU playback

The tenth epoch produced 14.75 seconds of audio for two new prompts
in 1.90 seconds including model load. With a text pipe still open,
Piper emitted PCM after 1.55 seconds. The 195,816 PCM bytes matched
the same input sent in a single call. Repeating an ONNX render with
the same settings also yielded identical bytes. The library and cinema
prompts and level-matched pairs are under `local/vits-piper/modern`.

The [published Piper Cori medium voice](https://huggingface.co/rhasspy/piper-voices/blob/787e2bde51f316fdd6727dbe37b765f37c766413/en/en_GB/cori/medium/MODEL_CARD)
is a separate comparison on new writing. Its model card attributes
training to Cori Samuel's Hi-Fi TTS recordings. Its recording overlap
with the held audiobook passages is unaudited. Direct audio input was
unavailable for this run, leaving voice identity, naturalness and
audible impulse review open. The small adaptation run supports a
budgeted continuation with explicit pacing diagnostics and an
inventory chapter split. The CLI stays on the selected Cori reader.
